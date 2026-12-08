// Headless streaming mode, for watching the sim live when you can only ssh in.
//
//   ssh ghcXX 'cd .../src && ./render cuda --stream' | python3 ../tools/viewer.py
//
// Instead of a GLUT window, this creates an offscreen OpenGL context on the GPU
// with EGL, so the sims (including CUDA-GL interop) run completely unchanged.
// After each frame the VBO is read back, packed, and written to stdout as
// (little-endian):
//
//   uint32 magic 'SPH4' | uint32 n | float32 boundsW | float32 boundsH
//   | float32 radius | uint16 xy[2n] | uint16 rgb565[n]
//
// x and y are fixed point across the box: 0 is the left/bottom wall and 65535
// the right/top, so ~0.001 world units, far below a pixel. That is 6 bytes per
// particle instead of the VBO's 20 (float4 xyzw + RGBA, where z, w and alpha
// never change in 2D). The network is the bottleneck, so this is what sets the
// frame rate. The sims keep their float4s: only this wire format is 2D, and 3D
// just needs a z here (or a projection to screen space).
//
// Frames are sent from a separate thread, so a slow link never slows the sim
// down: it keeps running in real time, and the sender always sends the newest
// frame and drops any it didn't get to.
//
// All other output (printf in the sims, etc.) is redirected to stderr.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include <EGL/egl.h>
#include "platformgl.h"
#include "stream.h"
#include "simParams.h"
#include "fixedStepper.h"

static const double kMaxFps = 60.0;       // like vsync
static const unsigned int kMagic = 0x34485053;   // "SPH4"

bool makeOffscreenContext() {
    unsetenv("DISPLAY");   // with ssh -X, EGL would otherwise try the forwarded display
    EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nullptr, nullptr)) return false;

    const EGLint cfgAttr[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                               EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
    EGLConfig cfg;
    EGLint numCfg = 0;
    if (!eglChooseConfig(dpy, cfgAttr, &cfg, 1, &numCfg) || numCfg < 1) return false;

    const EGLint pbAttr[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
    EGLSurface surf = eglCreatePbufferSurface(dpy, cfg, pbAttr);
    eglBindAPI(EGL_OPENGL_API);
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, nullptr);
    if (surf == EGL_NO_SURFACE || ctx == EGL_NO_CONTEXT) return false;
    if (!eglMakeCurrent(dpy, surf, surf, ctx)) return false;

    fprintf(stderr, "stream: EGL %s, OpenGL on %s\n",
            eglQueryString(dpy, EGL_VENDOR), (const char*)glGetString(GL_RENDERER));
    return true;
}

// World coordinate in [-size/2, size/2] -> 0..65535
static inline uint16_t quantize(float v, float size) {
    float t = (v / size + 0.5f) * 65535.f + 0.5f;
    return (uint16_t)fminf(fmaxf(t, 0.f), 65535.f);   // fmaxf also maps NaN to 0
}

// VBO bytes (layout in SPH_sim.h) -> one frame in the wire format above
static void packFrame(const unsigned char* vbo, int n, std::vector<unsigned char>& out) {
    const unsigned int hdr[2] = { kMagic, (unsigned int)n };
    const float world[3] = { kBoundsW, kBoundsH, kParticleRadius };
    const size_t hdrBytes = sizeof(hdr) + sizeof(world);
    out.resize(hdrBytes + 6 * (size_t)n);
    memcpy(out.data(), hdr, sizeof(hdr));
    memcpy(out.data() + sizeof(hdr), world, sizeof(world));

    uint16_t* xy  = (uint16_t*)(out.data() + hdrBytes);
    uint16_t* rgb = xy + 2 * n;
    const float* pos = (const float*)vbo;
    const unsigned char* col = vbo + vboColorOffset(n);
    for (int i = 0; i < n; i++) {
        xy[2 * i]     = quantize(pos[4 * i],     kBoundsW);
        xy[2 * i + 1] = quantize(pos[4 * i + 1], kBoundsH);
        const unsigned char* c = col + 4 * i;
        rgb[i] = (uint16_t)(((c[0] >> 3) << 11) | ((c[1] >> 2) << 5) | (c[2] >> 3));
    }
}

int runStream(SPH_sim* sim, float dt) {
    // stdout belongs to the frame stream from here on
    FILE* out = fdopen(dup(STDOUT_FILENO), "wb");
    dup2(STDERR_FILENO, STDOUT_FILENO);
    // stdout now goes to stderr, which over ssh is a pipe, so stdio would buffer
    // printf output in 4 KB blocks. Flush every line so debug prints show up live.
    setvbuf(stdout, nullptr, _IOLBF, 0);

    if (!makeOffscreenContext()) {
        fprintf(stderr, "stream: could not create an EGL OpenGL context (error 0x%x)\n", eglGetError());
        return 1;
    }

    // Same VBO setup as the windowed path in main.cpp
    const int n = sim->getNumParticles();
    const size_t bytes = vboBytes(n);
    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, bytes, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    sim->setup(vbo);

    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };

    // Hand-off to the sender: the sim thread swaps each new frame into `latest`
    // (replacing one the sender hasn't picked up yet), the sender swaps it out.
    // Buffers just circulate, so nothing is allocated after the first frames.
    std::mutex m;
    std::condition_variable cv;
    std::vector<unsigned char> latest;
    bool fresh = false;
    std::atomic<bool> viewerGone(false);
    std::atomic<int> sentFrames(0);
    std::atomic<long long> sendMicros(0);
    std::atomic<size_t> frameBytes(0);

    std::thread sender([&] {
        std::vector<unsigned char> buf;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return fresh; });
                buf.swap(latest);
                fresh = false;
            }
            auto t0 = Clock::now();
            // Blocks when ssh/the network can't keep up (the pipe fills)
            if (fwrite(buf.data(), 1, buf.size(), out) != buf.size() || fflush(out) != 0) {
                viewerGone = true;
                return;
            }
            sendMicros += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count();
            frameBytes = buf.size();
            sentFrames++;
        }
    });

    std::vector<unsigned char> vboCopy(bytes), packed;
    const auto minFrame = std::chrono::duration<double>(1.0 / kMaxFps);
    FixedStepper stepper(dt);   // same real-time stepping as the GLUT window

    // Once a second, print to stderr where each frame's time went
    auto statsStart = Clock::now();
    int statFrames = 0, statSteps = 0;
    double simSecs = 0;

    while (!viewerGone) {
        auto start = Clock::now();
        int steps = stepper.stepsThisFrame();
        for (int s = 0; s < steps; s++) sim->step(dt);
        sim->writeToVBO();

        // Kernel launches are async; this readback waits for all of them, so
        // start -> afterSim covers the whole sim + VBO write + readback + pack.
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glGetBufferSubData(GL_ARRAY_BUFFER, 0, bytes, vboCopy.data());
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        packFrame(vboCopy.data(), n, packed);
        {
            std::lock_guard<std::mutex> lk(m);
            latest.swap(packed);
            fresh = true;
        }
        cv.notify_one();
        auto afterSim = Clock::now();
        stepper.stepsTook(steps, secs(afterSim - start));   // readback above waited for the GPU

        simSecs += secs(afterSim - start);
        statFrames++;
        statSteps += steps;
        double window = secs(afterSim - statsStart);
        if (window >= 1.0) {
            int sent = sentFrames.exchange(0);
            long long us = sendMicros.exchange(0);
            fprintf(stderr, "stream: sim %5.1f frames/s, %4.0f steps/s, %5.2f ms/frame | sent %5.1f frames/s, %6.2f ms/frame, %zu bytes\n",
                    statFrames / window, statSteps / window, 1000 * simSecs / statFrames,
                    sent / window, sent ? us / 1000.0 / sent : 0.0, frameBytes.load());
            statsStart = afterSim;
            statFrames = statSteps = 0;
            simSecs = 0;
        }

        auto elapsed = Clock::now() - start;
        if (elapsed < minFrame) std::this_thread::sleep_for(minFrame - elapsed);
    }
    sender.join();
    return 0;
}
