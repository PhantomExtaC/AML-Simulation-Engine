
import sys
import numpy as np
from numba import cuda

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("CUDA available:", cuda.is_available())

if cuda.is_available():
    device = cuda.get_current_device()

    print("GPU:", device.name)
    print("Compute capability:", device.compute_capability)

    print("CUDA device detected successfully.")
else:
    print("CUDA unavailable.")
    print("Check WSL GPU access, toolkit, and Numba compatibility.")
