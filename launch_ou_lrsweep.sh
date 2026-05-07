#!/bin/bash
# Experiment #5: Adam learning rate sweep on OU
# Wandb project: soc_ou_lrsweep
# Shows AM was properly tuned (addressing reviewer 2gYS #6)
#
# GPU 6: lr = 1e-3, 5e-4, 1e-4  (sequential)
# GPU 7: lr = 5e-5, 1e-5, 5e-6  (sequential)

set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
mkdir -p logs

# ---- GPU 6 ----
nohup bash -c "
set -e
for lr in 1e-3 5e-4 1e-4; do
    CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_seeds \
        method=adam gpu_id=0 \
        adam.lr=\$lr \
        wandb.wandb_proj=soc_ou_lrsweep \
        wandb.run_name=ou_am_lr\${lr} \
        fig_dir=/tmp/ou_lrsweep/lr\${lr}
    echo \"Done lr=\$lr\"
done
" > logs/ou_lrsweep_gpu6.log 2>&1 &
echo "Launched lr sweep GPU 6 (1e-3, 5e-4, 1e-4) PID=$!"

# ---- GPU 7 ----
nohup bash -c "
set -e
for lr in 5e-5 1e-5 5e-6; do
    CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_seeds \
        method=adam gpu_id=0 \
        adam.lr=\$lr \
        wandb.wandb_proj=soc_ou_lrsweep \
        wandb.run_name=ou_am_lr\${lr} \
        fig_dir=/tmp/ou_lrsweep/lr\${lr}
    echo \"Done lr=\$lr\"
done
" > logs/ou_lrsweep_gpu7.log 2>&1 &
echo "Launched lr sweep GPU 7 (5e-5, 1e-5, 5e-6) PID=$!"

echo ""
echo "Monitor: tail -f logs/ou_lrsweep_gpu6.log"
echo "Monitor: tail -f logs/ou_lrsweep_gpu7.log"
