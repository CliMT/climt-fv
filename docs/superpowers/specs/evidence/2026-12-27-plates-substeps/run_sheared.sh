#!/bin/zsh
# The output of sheared.py, in output/. From the root of the repository: PYTHON=... zsh .../run_sheared.sh [PROCESSES]
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
here=${0:A:h}
if [[ $1 == part ]]; then
    words=(${(s: :)2})
    ${PYTHON:-python} -u $here/sheared.py $words > "$here/output/sheared_${${(j:_:)words}//./p}.txt" 2>&1
    echo "$2: exit $?"
    exit
fi
parts=(check)
for ra in 1e6 1e5 1e4; do for contrast in .1 .3; do parts+=("runs $ra $contrast 24"); done; done
parts+=("runs 1e6 .1 24 upwind5" "runs 1e6 .1 12")
for ra in 1e6 1e5 1e4; do for contrast in .1 .3; do for wind in 5 10 20 30 45; do
    parts+=("scan $ra $contrast 24 $wind"); done; done; done
for wind in 10 20 30; do parts+=("scan 1e6 .1 12 $wind" "scan 1e6 .1 24 $wind upwind5"); done
for wind in 20 30 45; do parts+=("package slice 1e6 .1 24 96 $wind"); done
parts+=("package slice 1e6 .3 24 96 60" "package slice 1e7 .1 24 96 30")
for lattice in squares hexagons; do for wind in 20 40; do parts+=("package $lattice 1e6 .1 8 24 $wind"); done; done
printf '%s\0' $parts | xargs -0 -n 1 -P ${1:-6} zsh $here/run_sheared.sh part
