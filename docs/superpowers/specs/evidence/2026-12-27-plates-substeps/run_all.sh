#!/bin/zsh
# All output, in output/, one file for each part. From the root of the repository:
#     PYTHON=... zsh .../run_all.sh [PROCESSES]
# Each process has one thread; 6 of them if not said otherwise. The part "cost" goes last and alone.
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
here=${0:A:h}

if [[ $1 == part ]]; then       # one part, its words separated by |
    words=("${(@s:|:)2}")
    ${PYTHON:-python} -u $here/$words[1].py "${(@)words[2,-1]}" > "$here/output/${${(j:_:)words}//[ .,]/_}.txt" 2>&1
    echo "$2: exit $?"
    exit
fi

parts=("modes|case|held|new" "runs|repeat|new" "runs|repeat|old" "modes|case|stages|new" "runs|when|stages" estimate
       "runs|check" "modes|case|held|old" "modes|apart" "runs|apart" "runs|when|before" "modes|case|before|new"
       "runs|accuracy")
for name in "12 cells" "36 cells" "contrast 0.02, 307 m" "contrast 0.3, 4600 m" "4600 m" "Ra 1000" "Ra 1e6" \
            "cells 4 x as wide" "cells 16 x as wide"; do
    parts+=("modes|other|$name|held" "modes|other|$name|stages" "runs|other|$name|stages")
done
for name in "12 cells" "contrast 0.3, 4600 m" "cells 4 x as wide"; do parts+=("runs|other|$name|held"); done
printf '%s\0' $parts | xargs -0 -n 1 -P ${1:-6} zsh $here/run_all.sh part
# waves.py compares with the output of modes.py, so after it
printf '%s\0' waves "controls|real" "controls|apart" "controls|sweep" "controls|substeps" \
    | xargs -0 -n 1 -P ${1:-6} zsh $here/run_all.sh part
zsh $here/run_all.sh part "runs|cost"
