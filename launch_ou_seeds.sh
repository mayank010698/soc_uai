#!/bin/bash
# Experiment #3: More seeds — FAM and AM on OU, seeds 0-6 (7 seeds)
# Wandb project: soc_ou_seeds
#
# GPU 6: FAM (NGD, cg_iters=20), all seeds sequentially
# GPU 7: AM  (Adam),             all seeds sequentially

set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
mkdir -p logs

# ---- GPU 6: FAM seeds ----
nohup bash -c "
set -e
for seed in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=6 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_seeds \
        method=ngd ngd.cg_iters=20 gpu_id=0 \
        seed=\$seed \
        wandb.run_name=ou_fam_seed\${seed} \
        fig_dir=/tmp/ou_seeds/fam_seed\${seed}
    echo \"Done FAM seed \$seed\"
done
" > logs/ou_seeds_fam.log 2>&1 &
echo "Launched FAM seeds (GPU 6) PID=$!"

# ---- GPU 7: AM seeds ----
nohup bash -c "
set -e
for seed in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=7 $PYTHON OU/run_ou_wallclock.py \
        --config-name ou_seeds \
        method=adam gpu_id=0 \
        seed=\$seed \
        wandb.run_name=ou_am_seed\${seed} \
        fig_dir=/tmp/ou_seeds/am_seed\${seed}
    echo \"Done AM seed \$seed\"
done
" > logs/ou_seeds_am.log 2>&1 &
echo "Launched AM seeds (GPU 7) PID=$!"

echo ""
echo "Monitor: tail -f logs/ou_seeds_fam.log"
echo "Monitor: tail -f logs/ou_seeds_am.log"
