# noise.sh IB FIRST LAST_EXCLUSIVE STEP NJOBS THREADS
cd "$(dirname "$0")"; export OMP_NUM_THREADS=$6 OPENBLAS_NUM_THREADS=$6 NUMBA_NUM_THREADS=$6 MKL_NUM_THREADS=$6
seq $2 $4 $(($3-1)) | xargs -P $5 -I{} sh -c "nice python run.py noise $1 {} $4 > logs/noise$1_{}.log 2>&1"
