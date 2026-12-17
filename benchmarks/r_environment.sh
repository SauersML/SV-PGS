#!/bin/bash
# Installs R with bigsnpr, bigstatsr and SBayesRC into the new folder $1, for benchmarks/methods.py. Linux on x86-64.
set -euo pipefail
folder=$1
[ -e "$folder/complete" ] && exit
work=$(mktemp -d)
curl -fsSL --retry 5 --retry-all-errors https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$work" bin/micromamba
MAMBA_ROOT_PREFIX=$work/mamba "$work/bin/micromamba" create -y -q -p "$folder" -c conda-forge \
  r-base=4.4 r-bigsnpr=1.12.21 r-bigstatsr=1.6.2 r-data.table r-stringi r-bh r-rcppeigen r-rcpparmadillo cxx-compiler make
export PATH="$folder/bin:$PATH"
echo 'CXX11STD = -std=gnu++17' > "$work/Makevars"  # SBayesRC asks for C++11, which RcppEigen no longer supports
R_MAKEVARS_USER=$work/Makevars Rscript -e 'install.packages("https://github.com/zhilizheng/SBayesRC/releases/download/v0.2.6/SBayesRC_0.2.6.tar.gz", repos = NULL, type = "source"); library(SBayesRC); library(bigsnpr); print(sapply(c("bigsnpr", "bigstatsr", "SBayesRC"), function(name) as.character(packageVersion(name))))'
touch "$folder/complete"
