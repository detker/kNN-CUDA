NVCC        = nvcc
R_INC      = /usr/share/R/include
TARGET      = libpipe.so
SRC         = pipe.cu
NVCCFLAGS   = -I$(R_INC) -Xcompiler -fPIC -arch=sm_61
LDFLAGS     = -shared -lcudart -lcublas

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET) *.o

