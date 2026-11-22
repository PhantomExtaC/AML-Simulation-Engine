#include <iostream>
#include <cuda_runtime.h>

__global__ void hello_gpu() {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    printf("Hello from GPU thread %d\n", id);
}

int main() {

    int threads = 10;
    int blocks = 1;

    hello_gpu<<<blocks, threads>>>();

    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess) {
        std::cerr << "Kernel launch failed: "
                  << cudaGetErrorString(error)
                  << std::endl;
        return 1;
    }

    error = cudaDeviceSynchronize();

    if (error != cudaSuccess) {
        std::cerr << "GPU execution failed: "
                  << cudaGetErrorString(error)
                  << std::endl;
        return 1;
    }

    std::cout << "CUDA execution completed."
              << std::endl;

    return 0;
}
