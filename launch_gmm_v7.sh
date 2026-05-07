#!/bin/bash
# SOC GMM v7: sigma=1, ld=1, 4 GPUs, all dims
#   Adam: lr  in {1e-2, 1e-3, 1e-4}
#   NGD:  kl  in {1e-2, 1e-3, 1e-4}  |  cg_iters=20
#   dims: 2, 5, 10, 50  |  seeds: 0-4  |  niters=1000  |  total: 120 runs
#   GPUs 4,5 -> d=2,5   (N_PARALLEL=5)
#   GPUs 6,7 -> d=10,50 (N_PARALLEL=5)

PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi

export WANDB_DIR=/tmp/wandb
mkdir -p logs "$WANDB_DIR"

run_adam() {
  local dim=$1 seed=$2 lr=$3 gpu=$4
  local name="adam_d${dim}_s${seed}_lr${lr}"
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON GMM/run_adam.py \
    --config-name gmm \
    "hydra.run.dir=/tmp/hydra/v7_${name}" \
    dim=$dim seed=$seed niters=1000 plot_every=200 \
    sigma=1 ld=1 adam.lr=$lr \
    wandb.wandb_proj=soc_gmm_v7_d${dim} \
    wandb.run_name=$name \
    fig_dir=/tmp/gmm/v7/d${dim}/$name \
    > logs/v7_${name}.log 2>&1
  echo "[GPU $gpu] done: $name"
}

run_ngd() {
  local dim=$1 seed=$2 kl=$3 gpu=$4
  local name="ngd_d${dim}_s${seed}_kl${kl}"
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON GMM/run_ngd.py \
    --config-name gmm \
    "hydra.run.dir=/tmp/hydra/v7_${name}" \
    dim=$dim seed=$seed niters=1000 plot_every=200 \
    sigma=1 ld=1 ngd.max_kl=$kl ngd.eps_step=$kl ngd.cg_iters=20 \
    wandb.wandb_proj=soc_gmm_v7_d${dim} \
    wandb.run_name=$name \
    fig_dir=/tmp/gmm/v7/d${dim}/$name \
    > logs/v7_${name}.log 2>&1
  echo "[GPU $gpu] done: $name"
}

export -f run_adam run_ngd
export PYTHON WANDB_DIR

gpu_worker() {
  local gpu=$1 n_parallel=$2
  shift 2
  local pids=()

  for job in "$@"; do
    while [ "${#pids[@]}" -ge "$n_parallel" ]; do
      local live=()
      for p in "${pids[@]}"; do
        kill -0 "$p" 2>/dev/null && live+=("$p")
      done
      pids=("${live[@]}")
      [ "${#pids[@]}" -ge "$n_parallel" ] && sleep 5
    done

    read -ra parts <<< "$job"
    if [ "${parts[0]}" == "adam" ]; then
      run_adam "${parts[1]}" "${parts[2]}" "${parts[3]}" "$gpu" &
    else
      run_ngd  "${parts[1]}" "${parts[2]}" "${parts[3]}" "$gpu" &
    fi
    pids+=($!)
  done

  wait "${pids[@]}"
}

export -f gpu_worker

# Build job lists per dim group
declare -a JOBS_SMALL JOBS_LARGE
i=0; j=0
for dim in 2 5; do
  for seed in 0 1 2 3 4; do
    for lr in 1e-2 1e-3 1e-4; do JOBS_SMALL[$((i++))]="adam $dim $seed $lr"; done
    for kl in 1e-2 1e-3 1e-4; do JOBS_SMALL[$((i++))]="ngd $dim $seed $kl"; done
  done
done
for dim in 10 50; do
  for seed in 0 1 2 3 4; do
    for lr in 1e-2 1e-3 1e-4; do JOBS_LARGE[$((j++))]="adam $dim $seed $lr"; done
    for kl in 1e-2 1e-3 1e-4; do JOBS_LARGE[$((j++))]="ngd $dim $seed $kl"; done
  done
done

N_SMALL=${#JOBS_SMALL[@]}
N_LARGE=${#JOBS_LARGE[@]}
echo "Small jobs (d=2,5):  $N_SMALL across GPUs 4,5 (N_PARALLEL=5)"
echo "Large jobs (d=10,50): $N_LARGE across GPUs 6,7 (N_PARALLEL=3)"

# GPUs 4,5 handle d=2,5 with N_PARALLEL=5
SMALL_GPUS=(4 5)
for ((g=0; g<2; g++)); do
  gpu=${SMALL_GPUS[$g]}
  my_jobs=()
  for ((k=g; k<N_SMALL; k+=2)); do my_jobs+=("${JOBS_SMALL[$k]}"); done
  gpu_worker "$gpu" 5 "${my_jobs[@]}" &
  echo "GPU $gpu worker started (${#my_jobs[@]} small jobs, PID $!)"
done

# GPUs 6,7 handle d=10,50 with N_PARALLEL=3
LARGE_GPUS=(6 7)
for ((g=0; g<2; g++)); do
  gpu=${LARGE_GPUS[$g]}
  my_jobs=()
  for ((k=g; k<N_LARGE; k+=2)); do my_jobs+=("${JOBS_LARGE[$k]}"); done
  gpu_worker "$gpu" 5 "${my_jobs[@]}" &
  echo "GPU $gpu worker started (${#my_jobs[@]} large jobs, PID $!)"
done

wait
echo "All $((N_SMALL + N_LARGE)) runs complete."
