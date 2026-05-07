#!/bin/bash
# OU Hard v4: 5 seeds each for Adam lr=1e-2, NGD kl=1e-2 cg=5, NGD kl=1e-2 cg=3
# GPU 6: Adam lr=1e-2 seeds 0-4, then NGD cg=3 seeds 0-4 (sequential)
# GPU 7: NGD cg=5 seeds 0-4 (sequential)
# Wandb project: soc_ou_hard_v4

set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
export WANDB_ENTITY=mayank98shri
mkdir -p logs

# ---- GPU 6: Adam lr=1e-2 seeds 0-4, then NGD cg=3 seeds 0-4 ----
nohup bash -c "
set -e
for seed in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_wallclock_hard \
        method=adam adam.lr=1e-2 gpu_id=0 \
        seed=\${seed} niters=10000 \
        wandb.wandb_proj=soc_ou_hard_v4 \
        wandb.run_name=ou_hard_adam_lr1e-2_seed\${seed} \
        fig_dir=/tmp/ou_hard_v4/adam_lr1e-2_seed\${seed}
    echo \"Done Adam lr=1e-2 seed=\${seed}\"
done
for seed in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_wallclock_hard \
        method=ngd ngd.max_kl=1e-2 ngd.eps_step=1e-2 ngd.cg_iters=3 gpu_id=0 \
        seed=\${seed} niters=10000 \
        wandb.wandb_proj=soc_ou_hard_v4 \
        wandb.run_name=ou_hard_ngd_kl1e-2_cg3_seed\${seed} \
        fig_dir=/tmp/ou_hard_v4/ngd_kl1e-2_cg3_seed\${seed}
    echo \"Done NGD cg=3 seed=\${seed}\"
done
" > logs/ou_hard_v4_gpu6.log 2>&1 &
echo "Launched GPU 6 chain (Adam seeds 0-4, NGD cg=3 seeds 0-4) PID=$!"

# ---- GPU 7: NGD cg=5 seeds 0-4 ----
nohup bash -c "
set -e
for seed in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_wallclock_hard \
        method=ngd ngd.max_kl=1e-2 ngd.eps_step=1e-2 ngd.cg_iters=5 gpu_id=0 \
        seed=\${seed} niters=10000 \
        wandb.wandb_proj=soc_ou_hard_v4 \
        wandb.run_name=ou_hard_ngd_kl1e-2_cg5_seed\${seed} \
        fig_dir=/tmp/ou_hard_v4/ngd_kl1e-2_cg5_seed\${seed}
    echo \"Done NGD cg=5 seed=\${seed}\"
done
" > logs/ou_hard_v4_gpu7.log 2>&1 &
echo "Launched GPU 7 chain (NGD cg=5 seeds 0-4) PID=$!"

echo ""
echo "Monitor: tail -f logs/ou_hard_v4_gpu6.log"
echo "Monitor: tail -f logs/ou_hard_v4_gpu7.log"
