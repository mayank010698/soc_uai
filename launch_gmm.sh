#!/bin/bash
# Experiment: Adam lr sweep vs NGD max_kl sweep, 1000 iters
# Adam: lr in {1e-2, 1e-3}       -> GPU 6 (sequential)
# NGD:  max_kl in {1e-3, 1e-2}   -> GPU 7 (sequential)
# Wandb project: soc_gmm_wallclock

set -e
PYTHON=/home/ec2-user/.conda/envs/soc_uai/bin/python

if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi
mkdir -p logs

py GMM/run_ngd.py \
  --config-name gmm \
  niters=2000 \
  ngd.max_kl=1e-2 \
  ngd.eps_step=1e-2 \
  ngd.cg_iters=5 \
  wandb.wandb_proj=soc_gmm \
  wandb.run_name=soc_gmm_lr_1e-2 \
  fig_dir=/tmp/gmm/ngd_lr_1e-2

