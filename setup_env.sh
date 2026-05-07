#!/bin/bash
# Creates the soc_uai conda environment with all required dependencies.
set -e

ENV_NAME=soc_uai

conda create -y -n $ENV_NAME python=3.11

conda run -n $ENV_NAME pip install \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128

conda run -n $ENV_NAME pip install \
    hydra-core \
    omegaconf \
    wandb \
    torchdiffeq \
    matplotlib \
    scipy \
    geomloss

echo ""
echo "Environment '$ENV_NAME' created. Activate with:"
echo "  conda activate $ENV_NAME"
