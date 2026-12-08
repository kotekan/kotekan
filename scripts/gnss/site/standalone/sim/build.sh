#!/bin/bash
# Build gnss_iqsim from this branch's replica bank and code generators.
set -e
cd "$(dirname "$(readlink -f "$0")")"
R=../../../../..
SRC="$R/lib/stages/gnss/gnssChannelizedReplica.cpp $R/lib/stages/gnss/gnssBandPlan.cpp $R/lib/stages/dspPfbPrototype.cpp $(ls $R/lib/stages/gnss/*Code.cpp)"
g++ -O3 -DNDEBUG -std=c++17 -fopenmp -march=native -I$R/lib/stages -I$R/lib/stages/gnss -I$R/lib/utils \
    -I$R/lib/core gnss_iqsim.cpp $SRC -o gnss_iqsim -lfftw3f -lpthread
