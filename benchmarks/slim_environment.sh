#!/bin/bash
# Installs SLiM for benchmarks/evolve.py into the new folder $1. Linux on x86-64. SLiM is GPL-3 and runs as a program of its own.
set -euo pipefail
folder=$1
[ -e "$folder/complete" ] && exit
work=$(mktemp -d)
curl -fsSL --retry 5 --retry-all-errors https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$work" bin/micromamba
export PATH="$work/bin:$PATH" MAMBA_ROOT_PREFIX=$work/mamba
micromamba create -y -q -p "$work/build" -c conda-forge cxx-compiler cmake make
mkdir "$work/source"
curl -fsSL --retry 5 --retry-all-errors https://github.com/MesserLab/SLiM/archive/refs/tags/v5.1.tar.gz | tar -xz -C "$work/source" --strip-components=1
export PATH="$work/build/bin:$PATH" CXX=x86_64-conda-linux-gnu-g++ CC=x86_64-conda-linux-gnu-gcc
cmake -S "$work/source" -B "$work/made" -D CMAKE_BUILD_TYPE=Release -D CMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" > "$work/log"
make -C "$work/made" -j 8 slim >> "$work/log" 2>&1 || { tail -30 "$work/log"; exit 1; }
mkdir -p "$folder/bin"
cp "$work/made/slim" "$folder/bin/slim"
"$folder/bin/slim" -version
touch "$folder/complete"
