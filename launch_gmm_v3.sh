#!/bin/bash
# SOC GMM v3: NGD vs Adam, sigma=2 ld=1 (theoretically correct)
#   Adam: lr  in {1e-2, 1e-3, 1e-4}
#   NGD:  kl  in {1e-2, 1e-3, 1e-4}    (dropped 1e-1, not useful)
#   dims: 2, 5, 10      |  seeds: 0-4  |  total: 75 runs  (dim=50 -> launch_gmm_v3_d50.sh)
#
# Each GPU runs N_PARALLEL jobs concurrently.

GPUS=(6 7)
N_PARALLEL=5
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi

export WANDB_DIR=/tmp/wandb
mkdir -p logs "$WANDB_DIR"

# ---- job runners ----

run_adam() {
  local dim=$1 seed=$2 lr=$3 gpu=$4
  local name="adam_d${dim}_s${seed}_lr${lr}"
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON GMM/run_adam.py \
    --config-name gmm \
    "hydra.run.dir=/tmp/hydra/${name}" \
    dim=$dim seed=$seed niters=5000 plot_every=1000 \
    sigma=2 ld=1 adam.lr=$lr \
    wandb.wandb_proj=soc_gmm_v3_d${dim} \
    wandb.run_name=$name \
    fig_dir=/tmp/gmm/v3/d${dim}/$name \
    > logs/${name}.log 2>&1
  echo "[GPU $gpu] done: $name"
}

run_ngd() {
  local dim=$1 seed=$2 kl=$3 gpu=$4
  local name="ngd_d${dim}_s${seed}_kl${kl}"
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON GMM/run_ngd.py \
    --config-name gmm \
    "hydra.run.dir=/tmp/hydra/${name}" \
    dim=$dim seed=$seed niters=5000 plot_every=1000 \
    sigma=2 ld=1 ngd.max_kl=$kl ngd.eps_step=$kl ngd.cg_iters=5 \
    wandb.wandb_proj=soc_gmm_v3_d${dim} \
    wandb.run_name=$name \
    fig_dir=/tmp/gmm/v3/d${dim}/$name \
    > logs/${name}.log 2>&1
  echo "[GPU $gpu] done: $name"
}

export -f run_adam run_ngd
export PYTHON WANDB_DIR

# ---- build job list ----

declare -a JOBS
i=0
for dim in 2 5 10; do
  for seed in 0 1 2 3 4; do
    for lr in 1e-2 1e-3 1e-4; do
      JOBS[$((i++))]="adam $dim $seed $lr"
    done
    for kl in 1e-2 1e-3 1e-4; do
      JOBS[$((i++))]="ngd $dim $seed $kl"
    done
  done
done

N_JOBS=${#JOBS[@]}
N_GPUS=${#GPUS[@]}
echo "Launching $N_JOBS jobs across ${N_GPUS} GPUs (${N_PARALLEL} parallel each): GPUs ${GPUS[*]}"

# ---- GPU worker: runs assigned jobs with max N_PARALLEL concurrent ----

gpu_worker() {
  local gpu=$1
  shift
  local pids=()

  for job in "$@"; do
    while [ "${#pids[@]}" -ge "$N_PARALLEL" ]; do
      local live=()
      for p in "${pids[@]}"; do
        kill -0 "$p" 2>/dev/null && live+=("$p")
      done
      pids=("${live[@]}")
      [ "${#pids[@]}" -ge "$N_PARALLEL" ] && sleep 5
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
export N_PARALLEL

# ---- distribute jobs round-robin and launch GPU workers ----

for ((g=0; g<N_GPUS; g++)); do
  gpu=${GPUS[$g]}
  my_jobs=()
  for ((j=g; j<N_JOBS; j+=N_GPUS)); do
    my_jobs+=("${JOBS[$j]}")
  done
  gpu_worker "$gpu" "${my_jobs[@]}" &
  echo "GPU $gpu worker started (${#my_jobs[@]} jobs, PID $!)"
done

wait
echo "All $N_JOBS runs complete."
