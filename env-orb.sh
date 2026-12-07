# Environment for the OrbMol (Apache-2.0) teacher pipeline: same as env.sh, but the orb-models venv.
source "$(dirname "${BASH_SOURCE[0]}")/.venv-orb/bin/activate"
export CXX=/usr/bin/g++-14 CC=/usr/bin/gcc-14
export WARP_LOG_LEVEL=error
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MLIP_TEACHER=orb-v3-conservative-omol
