cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="nice python run.py"; N=36
for x in "7 P" "4 P" "2 P" "2 T23" "2 T24"; do set -- $x; $PY inj $1 $2 0 4000 $N > logs/inj$1_$2.log 2>&1; done
for x in "2 P" "4 P" "7 P" "2 E" "4 E"; do set -- $x; $PY eff $1 $2 $N > logs/eff$1_$2.log 2>&1; done
for x in "2 E23" "2 E24" "2 E25" "2 E26" "4 E23" "4 E24" "4 E25" "4 E26" "2 H30" "2 H31" "2 H32" "2 H33" "4 H30" "4 H31" "4 H32" "4 H33" "4 H34" "4 H35"; do set -- $x; $PY inj $1 $2 0 4000 $N > logs/inj$1_$2.log 2>&1; done
echo finished > logs/inj_all.log
