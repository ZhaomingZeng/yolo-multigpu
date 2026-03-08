#!/bin/bash
# =============================================================================
# SLURM Job Script — YOLOv8 Multi-GPU Training on Explorer
# =============================================================================
# Submit with:  sbatch slurm/train_multigpu.sbatch
# Monitor with: squeue -u $USER
# Cancel with:  scancel <job_id>
# =============================================================================

#SBATCH --job-name=yolov8-multigpu
#SBATCH --output=runs/slurm_logs/%j_%x.out
#SBATCH --error=runs/slurm_logs/%j_%x.err
#SBATCH --time=04:00:00               # Max walltime (adjust as needed)
#SBATCH --partition=gpu                # GPU partition (check: sinfo -p gpu)
#SBATCH --nodes=1                      # Single node (Ultralytics DDP is single-node)
#SBATCH --ntasks-per-node=1            # 1 task — Ultralytics spawns DDP processes itself
#SBATCH --cpus-per-task=32             # CPU cores for data loading
#SBATCH --gres=gpu:1                   # Number of GPUs (adjust: 2, 4, etc.)
#SBATCH --mem=128G                     # Memory (adjust based on dataset size)
#SBATCH --mail-type=BEGIN,END,FAIL     # Email notifications
#SBATCH --mail-user=zeng.zhao@northeastern.edu  # UPDATE with your email

# =============================================================================
# Environment Setup
# =============================================================================
echo "============================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Job Name:     $SLURM_JOB_NAME"
echo "Node:         $(hostname)"
echo "GPUs:         $SLURM_GPUS_ON_NODE"
echo "CPUs:         $SLURM_CPUS_PER_TASK"
echo "Start Time:   $(date)"
echo "============================================"

# Load modules
module load anaconda3/2024.06
module load cuda/12.1.1

# Activate conda environment
conda activate yolo-multigpu

# Verify GPU visibility
echo ""
echo "CUDA devices visible:"
python -c "import torch; print(f'  GPU count: {torch.cuda.device_count()}'); [print(f'  [{i}] {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
echo ""

# =============================================================================
# Data Staging (copy to /scratch for fast I/O)
# =============================================================================
SCRATCH_DATA="/scratch/$USER/datasets"
LOCAL_DATA="data/coco128"

if [ ! -d "$SCRATCH_DATA/coco128" ]; then
    echo "Staging dataset to /scratch..."
    mkdir -p $SCRATCH_DATA
    cp -r $LOCAL_DATA $SCRATCH_DATA/
    echo "Dataset staged to $SCRATCH_DATA/coco128"
else
    echo "Dataset already staged at $SCRATCH_DATA/coco128"
fi

# =============================================================================
# Create log directory
# =============================================================================
mkdir -p runs/slurm_logs

# =============================================================================
# Training
# =============================================================================
echo ""
echo "Starting YOLOv8 multi-GPU training..."
echo "============================================"

# Ultralytics handles DDP internally — just call train.py directly.
# It detects multiple GPUs and spawns torchrun processes automatically.
python scripts/train.py \
    --config configs/train_explorer.yaml \
    --data coco128.yaml \
    --project /home/$USER/yolo-multigpu/runs/explorer

# =============================================================================
# Post-Training
# =============================================================================
echo ""
echo "============================================"
echo "Training complete!"
echo "End Time: $(date)"
echo "============================================"

# Print best weights location
echo "Best weights should be at: runs/explorer/train/weights/best.pt"
echo ""

# Optional: Copy results back from /scratch if needed
# cp -r /scratch/$USER/yolo_results/ runs/
