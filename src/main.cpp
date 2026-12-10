#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#include "platformgl.h"
#include "refRenderer.h"
#include "cudaRenderer.h"
#include "stream.h"
#include "benchmark.h"
#include "simParams.h"
#include "fixedStepper.h"

static const int kWindowW = 800;
static const int kWindowH = (int)(kWindowW * kBoundsH / kBoundsW);

static SPH_sim* gSim = nullptr;
static GLuint vbo = 0;
static float gDt = kDt;          // kDtPBF when run with "pbf"
static const char* gMode = "SPH";
static bool gUseGS = false;
static FixedStepper gStepper;
static int frames = 0;
static int stepsSinceTitle = 0;
static int lastFrameTime = 0;

static void display() {
    int steps = gStepper.stepsThisFrame();
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; s++) gSim->step(gDt);
    if (steps > 0) gSim->writeToVBO();
    // SPH kernels are async, so this undercounts them (the stepper then just
    // allows more steps, as before). PBF syncs every iteration so it's fine.
    gStepper.stepsTook(steps, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    stepsSinceTitle += steps;

    const int n = gSim->getNumParticles();
    glClear(GL_COLOR_BUFFER_BIT);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glVertexPointer(4, GL_FLOAT, 0, (const void*)0);
    glColorPointer(4, GL_UNSIGNED_BYTE, 0, (const void*)vboColorOffset(n));
    glDrawArrays(GL_POINTS, 0, n);
    glDisableClientState(GL_VERTEX_ARRAY);
    glDisableClientState(GL_COLOR_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glutSwapBuffers();

    frames++;
    int now = glutGet(GLUT_ELAPSED_TIME);   // ms
    if (now - lastFrameTime >= 1000) {
        float secs = (now - lastFrameTime) / 1000.f;
        char title[96];
        snprintf(title, sizeof(title), "%s - %.1f FPS, %.0f steps/s",
                 gMode, frames / secs, stepsSinceTitle / secs);
        glutSetWindowTitle(title);
        frames = 0;
        stepsSinceTitle = 0;
        lastFrameTime = now;
    }
}

static void idle() { glutPostRedisplay(); }

static SPH_sim* makeSim(bool useCuda, bool usePBF) {
    if (useCuda) return new CudaRenderer(kNumParticles, kSeed, 1.f, usePBF, gUseGS);
    return new RefRenderer(kNumParticles, kSeed, 1.f, usePBF, gUseGS);
}

static bool hasFlag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], flag) == 0) return true;
    return false;
}

static const char* kUsage =
    "usage: ./render [ref|cuda] [pbf [gs]] [--stream]   (any order; default ref)\n"
    "       ./render --bench N BOXSCALE STEPS [pbf [gs]] [--skip SECS] [--iters K] [--hz HZ] [quality] [gpu]\n";

int main(int argc, char** argv) {
    if (argc > 4 && strcmp(argv[1], "--bench") == 0) {
        bool benchPBF = false, benchGS = false, runCPU = true, quality = false;
        float skipSecs = 0.f, hz = 0.f;
        for (int i = 5; i < argc; i++) {
            if (!strcmp(argv[i], "pbf")) benchPBF = true;
            else if (!strcmp(argv[i], "gs")) benchGS = true;
            else if (!strcmp(argv[i], "gpu")) runCPU = false;
            else if (!strcmp(argv[i], "quality")) quality = true;
            else if (!strcmp(argv[i], "--skip") && i + 1 < argc) skipSecs = atof(argv[++i]);
            else if (!strcmp(argv[i], "--iters") && i + 1 < argc) gMaxIters = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--hz") && i + 1 < argc) hz = atof(argv[++i]);
            else { fprintf(stderr, "unknown bench argument '%s'\n%s", argv[i], kUsage); return 1; }
        }
        return runBenchmark(atoi(argv[2]), atof(argv[3]), atoi(argv[4]), skipSecs, benchPBF, benchGS, runCPU, hz, quality);
    }

    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (strcmp(a, "ref") && strcmp(a, "cuda") && strcmp(a, "pbf") && strcmp(a, "gs") && strcmp(a, "--stream")) {
            fprintf(stderr, "unknown argument '%s'\n%s", a, kUsage);
            return 1;
        }
    }
    bool useCuda = hasFlag(argc, argv, "cuda");
    bool usePBF = hasFlag(argc, argv, "pbf");
    gUseGS = hasFlag(argc, argv, "gs");
    if (gUseGS && !usePBF) {
        fprintf(stderr, "gs (Gauss-Seidel) is a PBF solver: use it with pbf\n");
        return 1;
    }
    if (usePBF) { gDt = kDtPBF; gMode = gUseGS ? "PBF-GS" : "PBF"; }
    gStepper = FixedStepper(gDt);
    // stderr: in --stream mode stdout is the frame stream
    fprintf(stderr, "render: %s sim, %s, dt = 1/%.0f s\n", useCuda ? "cuda" : "ref (CPU)", gMode, 1.f / gDt);

    if (hasFlag(argc, argv, "--stream"))   // headless, see stream.cpp
        return runStream(makeSim(useCuda, usePBF), gDt);

    // Create gl context
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE);
    glutInitWindowSize(kWindowW, kWindowH);
    glutCreateWindow("SPH");

    glClearColor(0.f, 0.f, 0.f, 1.f);
    glDisable(GL_DEPTH_TEST);

    // Map the sim box (world units) onto the window
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(-kBoundsW / 2, kBoundsW / 2, -kBoundsH / 2, kBoundsH / 2, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // Settings that make points look nice. Point size is in pixels.
    glPointSize(2.f * kParticleRadius * (kWindowW / kBoundsW));
    glEnable(GL_POINT_SMOOTH);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // Create sim and vbo
    gSim = makeSim(useCuda, usePBF);

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, vboBytes(gSim->getNumParticles()), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    gSim->setup(vbo);
    gSim->writeToVBO();   // so frames drawn before the first step aren't garbage

    glutDisplayFunc(display);
    glutIdleFunc(idle);
    lastFrameTime = glutGet(GLUT_ELAPSED_TIME);
    gStepper.reset();   // don't count GL/CUDA setup time as sim time
    glutMainLoop();
    return 0;
}
