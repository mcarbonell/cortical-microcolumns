CC ?= gcc
CFLAGS := -O3 -std=c11 -shared -fPIC

ifeq ($(OS),Windows_NT)
    TARGET := cortical_l1_kernel.dll
    CFLAGS := -O3 -std=c11 -shared -mavx2 -mfma
else
    UNAME_S := $(shell uname -s)
    ifeq ($(UNAME_S),Darwin)
        TARGET := libcortical_l1_kernel.dylib
    else
        TARGET := libcortical_l1_kernel.so
    endif
    LDFLAGS := -lm
endif

all: $(TARGET)

$(TARGET): cortical_l1_kernel.c
	$(CC) $(CFLAGS) -o $(TARGET) cortical_l1_kernel.c $(LDFLAGS)

clean:
	rm -f *.dll *.so *.dylib
