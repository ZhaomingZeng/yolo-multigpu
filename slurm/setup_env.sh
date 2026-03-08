#!/bin/bash
# =============================================================================
# Explorer HPC — Conda Environment Setup
# =============================================================================
# Run this once to create the conda environment for YOLOv8 training.
#
# Usage:
#   ssh explorer.rc.northeastern.edu
#   cd /work/$USER/yolo-multigpu
#   bash slurm/setup_env.sh
# =============================================================================

set -e

ENV_NAME="yolov8"

echo "============================================"
echo "Setting up conda environment: $ENV_NAME"
echo "============================================"

# Load modules (adjust versions based on what's available on Explorer)
# Run `module avail` to see available versions
module load anaconda3/2024.06
module load cuda/12.1.1

echo "[1/4] Creating conda environment..."
conda create -n $ENV_NAME python=3.10 -y

echo "[2/4] Activating environment..."
source activate $ENV_NAME

echo "[3/4] Installing PyTorch with CUDA..."
# Use the CUDA version matching Explorer's modules
# Check https://pytorch.org/get-started/locally/ for the right command
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "[4/4] Installing Ultralytics and dependencies..."
pip install ultralytics
pip install tensorboard
pip install pyyaml

# Optional: Weights & Biases
# pip install wandb

echo ""
echo "============================================"
echo "Setup complete!"
echo "============================================"
echo "Environment: $ENV_NAME"
echo ""
echo "To activate:  conda activate $ENV_NAME"
echo "To verify:    python -c 'import torch; print(torch.cuda.device_count())'"
echo ""
echo "IMPORTANT: Update module versions in this script and in"
echo "  slurm/train_multigpu.sbatch to match Explorer's available modules."
echo "  Run 'module avail cuda' and 'module avail anaconda3' to check."
echo "============================================"
