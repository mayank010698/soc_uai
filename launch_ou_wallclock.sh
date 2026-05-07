#!/bin/bash
# Experiment: Adam lr sweep vs NGD max_kl sweep, 1000 iters
# Adam: lr in {1e-2, 1e-3}       -> GPU 6 (sequential)
# NGD:  max_kl in {1e-3, 1e-2}   -> GPU 7 (sequential)
# Wandb project: soc_ou_wallclock_v3

set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
mkdir -p logs

# ---- GPU 6: Adam LR sweep ----
nohup bash -c "
set -e
for lr in 1e-2 1e-3; do
    CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_wallclock \
        method=adam adam.lr=\${lr} gpu_id=0 \
        niters=2000 \
        wandb.wandb_proj=soc_ou_wallclock_v3 \
        wandb.run_name=ou_wallclock_adam_lr\${lr} \
        fig_dir=/tmp/ou_wallclock_v3/adam_lr\${lr}
    echo \"Done Adam lr=\${lr}\"
done
" > logs/ou_wallclock_v3_gpu6.log 2>&1 &
echo "Launched GPU 6 chain (Adam lr=1e-2, 1e-3) PID=$!"

# ---- GPU 7: NGD max_kl sweep (cg_iters=20) ----
nohup bash -c "
set -e
for kl in 1e-3 1e-2; do
    CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_wallclock \
        method=ngd ngd.max_kl=\${kl} ngd.eps_step=\${kl} ngd.cg_iters=20 gpu_id=0 \
        niters=2000 \
        wandb.wandb_proj=soc_ou_wallclock_v3 \
        wandb.run_name=ou_wallclock_ngd_kl\${kl} \
        fig_dir=/tmp/ou_wallclock_v3/ngd_kl\${kl}
    echo \"Done NGD max_kl=\${kl}\"
done
" > logs/ou_wallclock_v3_gpu7.log 2>&1 &
echo "Launched GPU 7 chain (NGD max_kl=1e-3, 1e-2) PID=$!"

echo ""
echo "Monitor: tail -f logs/ou_wallclock_v3_gpu6.log"
echo "Monitor: tail -f logs/ou_wallclock_v3_gpu7.log"
