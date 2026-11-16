# source this: activates venv and sets a C++20-capable compiler for torch.compile
source "$(dirname "${BASH_SOURCE[0]}")/.venv/bin/activate"
export CXX=/usr/bin/g++-14 CC=/usr/bin/gcc-14
export WARP_LOG_LEVEL=error
# one thread per process by default (UMA workers otherwise spin ~4 cores each via OpenMP/BLAS);
# override explicitly for training (OMP_NUM_THREADS=4) where needed
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
