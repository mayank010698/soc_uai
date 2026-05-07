#!/bin/bash
# Experiment: Adam vs NGD, hard OU (coeffA=1, coeffP=1, coeffQ=2, dim=20)
# Adam: lr=1e-3                          -> GPU 6
# NGD:  max_kl=1e-3, cg_iters in {5,10} -> GPU 7 (sequential)
# Wandb project: soc_ou_wallclock_hard

set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
mkdir -p logs

# ---- GPU 6: Adam lr=1e-3 ----
nohup bash -c "
set -e
CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
    --config-name ou_wallclock_hard \
    method=adam adam.lr=1e-3 gpu_id=0 \
    niters=2000 \
    wandb.wandb_proj=soc_ou_wallclock_hard \
    wandb.run_name=ou_wallclock_hard_adam_lr1e-3 \
    fig_dir=/tmp/ou_wallclock_hard/adam_lr1e-3
echo 'Done Adam lr=1e-3'
" > logs/ou_wallclock_hard_gpu6.log 2>&1 &
echo "Launched GPU 6 (Adam lr=1e-3) PID=$!"

# ---- GPU 7: NGD max_kl=1e-3, cg_iters=5 then 10 ----
nohup bash -c "
set -e
for cg in 5 10; do
    CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_wallclock_hard \
        method=ngd ngd.max_kl=1e-3 ngd.eps_step=1e-3 ngd.cg_iters=\${cg} gpu_id=0 \
        niters=2000 \
        wandb.wandb_proj=soc_ou_wallclock_hard \
        wandb.run_name=ou_wallclock_hard_ngd_cg\${cg} \
        fig_dir=/tmp/ou_wallclock_hard/ngd_cg\${cg}
    echo \"Done NGD cg=\${cg}\"
done
" > logs/ou_wallclock_hard_gpu7.log 2>&1 &
echo "Launched GPU 7 chain (NGD cg=5, 10) PID=$!"

echo ""
echo "Monitor: tail -f logs/ou_wallclock_hard_gpu6.log"
echo "Monitor: tail -f logs/ou_wallclock_hard_gpu7.log"
