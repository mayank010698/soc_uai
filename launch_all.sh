#!/bin/bash
# Master launch: all rebuttal experiments sequentially on GPU 6 and GPU 7.
# One run per GPU at a time to respect available memory.
#
# GPU 6: wallclock (Adam, NGD-5, NGD-10) -> lr sweep (1e-3, 5e-4, 1e-4) -> FAM seeds
# GPU 7: wallclock (NGD-15, NGD-20)      -> AM seeds -> lr sweep (5e-5, 1e-5, 5e-6)

set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python
if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
mkdir -p logs

# ============================================================
# GPU 6 chain
# ============================================================
nohup bash -c '
set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

echo "[GPU6] === WALLCLOCK: Adam ==="
CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_wallclock method=adam gpu_id=0 \
    wandb.run_name=ou_wallclock_adam fig_dir=/tmp/ou_wallclock/adam

echo "[GPU6] === WALLCLOCK: NGD cg=5 ==="
CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_wallclock method=ngd ngd.cg_iters=5 gpu_id=0 \
    wandb.run_name=ou_wallclock_ngd_cg5 fig_dir=/tmp/ou_wallclock/ngd_cg5

echo "[GPU6] === WALLCLOCK: NGD cg=10 ==="
CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_wallclock method=ngd ngd.cg_iters=10 gpu_id=0 \
    wandb.run_name=ou_wallclock_ngd_cg10 fig_dir=/tmp/ou_wallclock/ngd_cg10

echo "[GPU6] === LR SWEEP: lr=1e-3 ==="
CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_seeds method=adam gpu_id=0 adam.lr=1e-3 \
    wandb.wandb_proj=soc_ou_lrsweep wandb.run_name=ou_am_lr1e-3 \
    fig_dir=/tmp/ou_lrsweep/lr1e-3

echo "[GPU6] === LR SWEEP: lr=5e-4 ==="
CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_seeds method=adam gpu_id=0 adam.lr=5e-4 \
    wandb.wandb_proj=soc_ou_lrsweep wandb.run_name=ou_am_lr5e-4 \
    fig_dir=/tmp/ou_lrsweep/lr5e-4

echo "[GPU6] === LR SWEEP: lr=1e-4 ==="
CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_seeds method=adam gpu_id=0 adam.lr=1e-4 \
    wandb.wandb_proj=soc_ou_lrsweep wandb.run_name=ou_am_lr1e-4 \
    fig_dir=/tmp/ou_lrsweep/lr1e-4

echo "[GPU6] === SEEDS: FAM seed 0-6 ==="
for seed in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_seeds method=ngd ngd.cg_iters=20 gpu_id=0 \
        seed=$seed wandb.wandb_proj=soc_ou_seeds \
        wandb.run_name=ou_fam_seed${seed} \
        fig_dir=/tmp/ou_seeds/fam_seed${seed}
    echo "[GPU6] Done FAM seed $seed"
done

echo "[GPU6] ALL DONE"
' > logs/gpu6.log 2>&1 &
echo "GPU 6 chain started (PID $!)"

# ============================================================
# GPU 7 chain
# ============================================================
nohup bash -c '
set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

echo "[GPU7] === WALLCLOCK: NGD cg=15 ==="
CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_wallclock method=ngd ngd.cg_iters=15 gpu_id=0 \
    wandb.run_name=ou_wallclock_ngd_cg15 fig_dir=/tmp/ou_wallclock/ngd_cg15

echo "[GPU7] === WALLCLOCK: NGD cg=20 ==="
CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_wallclock method=ngd ngd.cg_iters=20 gpu_id=0 \
    wandb.run_name=ou_wallclock_ngd_cg20 fig_dir=/tmp/ou_wallclock/ngd_cg20

echo "[GPU7] === SEEDS: AM seed 0-6 ==="
for seed in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_seeds method=adam gpu_id=0 \
        seed=$seed wandb.wandb_proj=soc_ou_seeds \
        wandb.run_name=ou_am_seed${seed} \
        fig_dir=/tmp/ou_seeds/am_seed${seed}
    echo "[GPU7] Done AM seed $seed"
done

echo "[GPU7] === LR SWEEP: lr=5e-5 ==="
CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_seeds method=adam gpu_id=0 adam.lr=5e-5 \
    wandb.wandb_proj=soc_ou_lrsweep wandb.run_name=ou_am_lr5e-5 \
    fig_dir=/tmp/ou_lrsweep/lr5e-5

echo "[GPU7] === LR SWEEP: lr=1e-5 ==="
CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_seeds method=adam gpu_id=0 adam.lr=1e-5 \
    wandb.wandb_proj=soc_ou_lrsweep wandb.run_name=ou_am_lr1e-5 \
    fig_dir=/tmp/ou_lrsweep/lr1e-5

echo "[GPU7] === LR SWEEP: lr=5e-6 ==="
CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_seeds method=adam gpu_id=0 adam.lr=5e-6 \
    wandb.wandb_proj=soc_ou_lrsweep wandb.run_name=ou_am_lr5e-6 \
    fig_dir=/tmp/ou_lrsweep/lr5e-6

echo "[GPU7] ALL DONE"
' > logs/gpu7.log 2>&1 &
echo "GPU 7 chain started (PID $!)"

echo ""
echo "Monitor GPU 6: tail -f logs/gpu6.log"
echo "Monitor GPU 7: tail -f logs/gpu7.log"
