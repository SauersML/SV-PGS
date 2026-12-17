#!/bin/bash
# Installs the methods of benchmarks/rivals.py into the new folder $1, each at a pinned version. Linux on x86-64.
# Licences: gmrm, gVAMP and PRS-CS are MIT, LDAK and PLINK 2 are GPL-3. They run as programs of their own.
set -euo pipefail
folder=$1
[ -e "$folder/complete" ] && exit
work=$(mktemp -d)
curl -fsSL --retry 5 --retry-all-errors https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$work" bin/micromamba
MAMBA_ROOT_PREFIX=$work/mamba "$work/bin/micromamba" create -y -q -p "$folder" -c conda-forge -c bioconda \
  python=3.12 numpy=1.26 scipy=1.11 h5py=3.10 openmpi openmpi-mpicxx libboost-devel zlib gxx make git plink2
export PATH="$folder/bin:$PATH"

source_of() { # OWNER/REPOSITORY COMMIT: the commit's files in $folder/src/REPOSITORY
  mkdir -p "$folder/src/${1#*/}"
  curl -fsSL --retry 5 --retry-all-errors "https://github.com/$1/archive/$2.tar.gz" | tar -xz -C "$folder/src/${1#*/}" --strip-components=1
}
source_of medical-genomics-group/gmrm f561d2c47534cff71bf829e2b9c6fb97bf58cf61
source_of medical-genomics-group/gVAMP 44117e9829d86b4408185939af95bfbfc9b10f6c
source_of getian107/PRScs fbc9ec017652f0b40a6ab47f63747d97fa7d033b

# The authors' flags, but for a CPU with AVX2 instead of the building machine's own, so that every node runs the same
# code. gVAMP's -DMANVECT is left out: it needs AVX-512, and without it the same sums run in portable code.
export OMPI_CXX=x86_64-conda-linux-gnu-g++
(cd "$folder/src/gmrm" && mpic++ -Ofast -std=c++17 -fopenmp -march=x86-64-v3 -I"$folder/include" src/*.cpp -L"$folder/lib" -Wl,-rpath,"$folder/lib" -lz -o "$folder/bin/gmrm")
(cd "$folder/src/gVAMP" && mpic++ apps/main_real.cpp src/vamp.cpp src/utilities.cpp src/data.cpp src/options.cpp -Iinclude -I"$folder/include" \
  -march=x86-64-v3 -Ofast -g -fopenmp -D_GLIBCXX_DEBUG -L"$folder/lib" -Wl,-rpath,"$folder/lib" -lstdc++fs -o "$folder/bin/gvamp")

curl -fsSL --retry 5 --retry-all-errors -o "$folder/bin/ldak" https://github.com/dougspeed/LDAK/raw/78573c112d47e1a5e93fa1aa9764cebcf1ad74a4/ldak7.01.linux
[ "$(git hash-object "$folder/bin/ldak")" = 61955d94096f679aaecb49ff14662b6ccb07e3cc ]
chmod +x "$folder/bin/ldak"
plink2 --version
touch "$folder/complete"
