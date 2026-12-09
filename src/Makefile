EXECUTABLE := render
LDFLAGS=-L/usr/local/cuda-11.7/lib64/ -lcudart
CU_FILES   := cudaRenderer.cu
CU_DEPS    :=
CC_FILES   := main.cpp refRenderer.cpp stream.cpp benchmark.cpp
LOGS	   := logs

all: $(EXECUTABLE)

###########################################################

ARCH=$(shell uname | sed -e 's/-.*//g')
OBJDIR=objs
CXX=g++-11 -m64
CXXFLAGS=-O3 -Wall -g -pthread
HOSTNAME=$(shell hostname)

LIBS       :=
FRAMEWORKS :=

NVCCFLAGS=-O3 -m64 --gpu-architecture compute_61 -ccbin /usr/bin/g++-11
LIBS += GL glut cudart EGL

LDLIBS  := $(addprefix -l, $(LIBS))
LDFRAMEWORKS := $(addprefix -framework , $(FRAMEWORKS))

NVCC=nvcc

OBJS=$(OBJDIR)/main.o $(OBJDIR)/refRenderer.o $(OBJDIR)/cudaRenderer.o $(OBJDIR)/stream.o $(OBJDIR)/benchmark.o



.PHONY: dirs clean

default: $(EXECUTABLE)

dirs:
		mkdir -p $(OBJDIR)/

clean:
		rm -rf $(OBJDIR) *~ $(EXECUTABLE) $(LOGS) *.ppm

check:	default
		./checker.pl

export: $(EXFILES)
	cp -p $(EXFILES) $(STARTER)


$(EXECUTABLE): dirs $(OBJS)
		$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LDFLAGS) $(LDLIBS) $(LDFRAMEWORKS)




# Every object also depends on every header: otherwise a header change (e.g. a
# constructor signature) leaves stale objects and the link fails.
HEADERS := $(wildcard *.h)

$(OBJDIR)/%.o: %.cpp $(HEADERS)
		$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu $(HEADERS)
		$(NVCC) $< $(NVCCFLAGS) -c -o $@
