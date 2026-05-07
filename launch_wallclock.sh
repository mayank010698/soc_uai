#!/bin/bash
# Launch wall-clock timing comparison across GPU 6 and GPU 7.
# NGD variants: cg_iters in {5, 10, 15, 20}; plus Adam baseline.
#
# GPU 6: Adam, NGD-5, NGD-10
# GPU 7: NGD-15, NGD-20

set -e

if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

mkdir -p logs

cd GMM

# ---- GPU 6 ----
CUDA_VISIBLE_DEVICES=6 python run_wallclock.py \
    --config-name wallclock \
    method=adam \
    gpu_id=0 \
    wandb.run_name=wallclock_adam \
    fig_dir=/tmp/wallclock/adam \
    > ../logs/adam.log 2>&1 &
echo "Launched Adam on GPU 6 (PID $!)"

CUDA_VISIBLE_DEVICES=6 python run_wallclock.py \
    --config-name wallclock \
    method=ngd \
    ngd.cg_iters=5 \
    gpu_id=0 \
    wandb.run_name=wallclock_ngd_cg5 \
    fig_dir=/tmp/wallclock/ngd_cg5 \
    > ../logs/ngd_cg5.log 2>&1 &
echo "Launched NGD-5 on GPU 6 (PID $!)"

CUDA_VISIBLE_DEVICES=6 python run_wallclock.py \
    --config-name wallclock \
    method=ngd \
    ngd.cg_iters=10 \
    gpu_id=0 \
    wandb.run_name=wallclock_ngd_cg10 \
    fig_dir=/tmp/wallclock/ngd_cg10 \
    > ../logs/ngd_cg10.log 2>&1 &
echo "Launched NGD-10 on GPU 6 (PID $!)"

# ---- GPU 7 ----
CUDA_VISIBLE_DEVICES=7 python run_wallclock.py \
    --config-name wallclock \
    method=ngd \
    ngd.cg_iters=15 \
    gpu_id=0 \
    wandb.run_name=wallclock_ngd_cg15 \
    fig_dir=/tmp/wallclock/ngd_cg15 \
    > ../logs/ngd_cg15.log 2>&1 &
echo "Launched NGD-15 on GPU 7 (PID $!)"

CUDA_VISIBLE_DEVICES=7 python run_wallclock.py \
    --config-name wallclock \
    method=ngd \
    ngd.cg_iters=20 \
    gpu_id=0 \
    wandb.run_name=wallclock_ngd_cg20 \
    fig_dir=/tmp/wallclock/ngd_cg20 \
    > ../logs/ngd_cg20.log 2>&1 &
echo "Launched NGD-20 on GPU 7 (PID $!)"

echo ""
echo "All 5 runs launched. Monitor with:"
echo "  tail -f logs/adam.log"
echo "  tail -f logs/ngd_cg5.log"
echo "  tail -f logs/ngd_cg10.log"
echo "  tail -f logs/ngd_cg15.log"
echo "  tail -f logs/ngd_cg20.log"
