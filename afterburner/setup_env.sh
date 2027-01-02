#!/usr/bin/env bash
# Everything the afterburner needs: a conda environment (environment.yml), Pythia 8.316 and SMASH.
#   afterburner/setup_env.sh [-j CORES]        run again to continue: finished parts are kept
#   PYTHIA8_PREFIX=DIR   use this Pythia 8.316 instead of building one in <repository>/pythia8316
#   ENV_NAME=NAME        name of the conda environment (default smash-afterburner)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); repo=$(dirname "$here")
env=${ENV_NAME:-smash-afterburner}; pythia=${PYTHIA8_PREFIX:-$repo/pythia8316}
jobs=$(getconf _NPROCESSORS_ONLN)
while getopts j:h o; do case $o in j) jobs=$OPTARG;; *) sed -n 2,6p "$0"; exit 0;; esac; done
command -v conda >/dev/null || { echo "conda not found: install miniforge first" >&2; exit 1; }
unset PYTHONPATH LD_LIBRARY_PATH
set +u; source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | awk '{print $1}' | grep -qx "$env" || conda env create -y -q -n "$env" -f "$here/environment.yml"
conda activate "$env"; set -u
# the environment's own compiler, without flags from another environment active before
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CONDA_BUILD_SYSROOT
for c in c++ g++ clang++; do [ -x "$CONDA_PREFIX/bin/$c" ] && { export CXX=$CONDA_PREFIX/bin/$c; break; }; done
for c in cc gcc clang; do [ -x "$CONDA_PREFIX/bin/$c" ] && { export CC=$CONDA_PREFIX/bin/$c; break; }; done
omp=()
if [ "$(uname)" = Darwin ]; then
  # Apple's compiler: linked with conda's ld64, SMASH does not know its own input keys (Collision_Term).
  # OpenMP from the environment: Homebrew's next to the one OpenBLAS (GSL) loads aborts at the start.
  export CXX=/usr/bin/clang++ CC=/usr/bin/clang
  omp=(-DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$CONDA_PREFIX/include" -DOpenMP_CXX_LIB_NAMES=omp
       -DOpenMP_omp_LIBRARY="$CONDA_PREFIX/lib/libomp.dylib")
fi
echo "== conda environment $env: $CONDA_PREFIX"

if [ ! -f "$pythia/lib/libpythia8.a" ]; then
  [ -z "${PYTHIA8_PREFIX:-}" ] || { echo "no lib/libpythia8.a in PYTHIA8_PREFIX=$pythia" >&2; exit 1; }
  echo "== Pythia 8.316 -> $pythia"
  cd "$repo"; curl -fsSL https://pythia.org/releases/pythia83/pythia8316.tgz -o pythia8316.tgz
  tar xf pythia8316.tgz; rm pythia8316.tgz; cd pythia8316
  ./configure --cxx="$CXX" --cxx-common="-std=c++17 -O3 -fPIC -pthread" > configure.log
  make -j"$jobs" > make.log 2>&1 || { tail -20 make.log >&2; exit 1; }
fi
v=$(sed -n 's/.*PYTHIA_VERSION_INTEGER \([0-9]*\).*/\1/p' "$pythia/include/Pythia8/Pythia.h")
[ "$v" = 8316 ] || { echo "$pythia is Pythia $v, SMASH 3.3 needs 8316" >&2; exit 1; }

echo "== SMASH -> $repo/build/smash"
mkdir -p "$repo/build"; cd "$repo/build"
# macOS: a build/ made with conda's compiler would keep it
[ "$(uname)" != Darwin ] || [ ! -f CMakeCache.txt ] || grep -q '^CMAKE_CXX_COMPILER:.*/usr/bin/clang++$' CMakeCache.txt \
  || rm -rf CMakeCache.txt CMakeFiles
# no GPU: its kernels are for potentials, which an afterburner run does not have
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$CONDA_PREFIX/lib" -DSMASH_USE_GPU=OFF \
  -DTRY_USE_ROOT=OFF -DTRY_USE_HEPMC=OFF -DTRY_USE_RIVET=OFF \
  ${omp[@]+"${omp[@]}"} \
  -DPythia_INCLUDE_DIR="$pythia/include" -DPythia_LIBRARY="$pythia/lib/libpythia8.a" \
  -DPythia_XMLDOC_DIR="$pythia/share/Pythia8/xmldoc" > cmake.log 2>&1 || { tail -20 cmake.log >&2; exit 1; }
make -j"$jobs" smash > make.log 2>&1 || { grep -n -A5 'error' make.log | head -40 >&2; exit 1; }
echo "$pythia/share/Pythia8/xmldoc" > pythia8data.txt      # run_afterburner.py sets PYTHIA8DATA from it
./smash --version | head -3
echo "== done.  conda activate $env; python $here/run_afterburner.py --help"
