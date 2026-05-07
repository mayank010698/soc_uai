#!/bin/bash
# Mode-collapse ablation: NGD max_kl sweep + Adam lr sweep
#
# GPU 6: NGD max_kl=1e-2, NGD max_kl=1e-3 (sequential)
# GPU 7: Adam lr=1e-4, Adam lr=1e-5, Adam lr=1e-6 (sequential)

set -e

PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
mkdir -p logs

# GPU 6: NGD runs sequentially
(
  CUDA_VISIBLE_DEVICES=6 $PYTHON GMM/run_ngd.py \
    --config-name gmm \
    niters=2000 \
    sigma=2 \
    ld=0.1 \
    ngd.max_kl=1e-2 \
    ngd.eps_step=1e-2 \
    ngd.cg_iters=5 \
    wandb.wandb_proj=soc_gmm_collapse \
    wandb.run_name=ngd_kl1e-2 \
    fig_dir=/tmp/gmm/collapse/ngd_kl1e-2 \
    > logs/ngd_kl1e-2.log 2>&1

  CUDA_VISIBLE_DEVICES=6 $PYTHON GMM/run_ngd.py \
    --config-name gmm \
    niters=2000 \
    sigma=2 \
    ld=0.1 \
    ngd.max_kl=1e-3 \
    ngd.eps_step=1e-3 \
    ngd.cg_iters=5 \
    wandb.wandb_proj=soc_gmm_collapse \
    wandb.run_name=ngd_kl1e-3 \
    fig_dir=/tmp/gmm/collapse/ngd_kl1e-3 \
    > logs/ngd_kl1e-3.log 2>&1
) &
echo "Launched NGD max_kl=1e-2 then 1e-3 on GPU 6 (PID $!)"

# GPU 7: Adam lr sweep sequentially
(
  CUDA_VISIBLE_DEVICES=7 $PYTHON GMM/run_adam.py \
    --config-name gmm \
    niters=2000 \
    sigma=2 \
    ld=0.1 \
    adam.lr=1e-4 \
    wandb.wandb_proj=soc_gmm_collapse \
    wandb.run_name=adam_lr1e-4 \
    fig_dir=/tmp/gmm/collapse/adam_lr1e-4 \
    > logs/adam_lr1e-4.log 2>&1

  CUDA_VISIBLE_DEVICES=7 $PYTHON GMM/run_adam.py \
    --config-name gmm \
    niters=2000 \
    sigma=2 \
    ld=0.1 \
    adam.lr=1e-5 \
    wandb.wandb_proj=soc_gmm_collapse \
    wandb.run_name=adam_lr1e-5 \
    fig_dir=/tmp/gmm/collapse/adam_lr1e-5 \
    > logs/adam_lr1e-5.log 2>&1

  CUDA_VISIBLE_DEVICES=7 $PYTHON GMM/run_adam.py \
    --config-name gmm \
    niters=2000 \
    sigma=2 \
    ld=0.1 \
    adam.lr=1e-6 \
    wandb.wandb_proj=soc_gmm_collapse \
    wandb.run_name=adam_lr1e-6 \
    fig_dir=/tmp/gmm/collapse/adam_lr1e-6 \
    > logs/adam_lr1e-6.log 2>&1
) &
echo "Launched Adam lr=1e-4,1e-5,1e-6 on GPU 7 (PID $!)"

echo ""
echo "All runs launched. Monitor with:"
echo "  tail -f logs/ngd_kl1e-2.log"
echo "  tail -f logs/ngd_kl1e-3.log"
echo "  tail -f logs/adam_lr1e-4.log"
echo "  tail -f logs/adam_lr1e-5.log"
echo "  tail -f logs/adam_lr1e-6.log"
