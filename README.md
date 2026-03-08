# YOLOv8 Multi-GPU Training Pipeline

A portable YOLOv8 training pipeline designed to run **locally on Apple Silicon (MPS)** for rapid prototyping and on **Northeastern's Explorer HPC cluster** for full-scale multi-GPU training via SLURM.

## Project Structure

```
yolo-multigpu/
├── configs/
│   ├── data.yaml              # Dataset paths & class definitions (COCO128)
│   ├── train_local.yaml       # Local MPS training config
│   └── train_explorer.yaml    # Explorer multi-GPU DDP config
├── scripts/
│   ├── train.py               # Unified training entry point
│   ├── evaluate.py            # Evaluation & visualization
│   └── export_model.py        # Export to ONNX / CoreML / TorchScript
├── slurm/
│   ├── setup_env.sh           # Conda environment setup on Explorer
│   └── train_multigpu.sbatch  # SLURM job submission script
├── data/
│   └── README.md              # Dataset placement instructions
├── runs/                      # Training outputs (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

### 1. Local Setup (MacBook M5)

```bash
# Clone & enter project
git clone <your-repo-url> && cd yolo-multigpu

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download COCO128 (auto-downloads on first run, or manually):
yolo detect train data=coco128.yaml model=yolov8n.pt epochs=1 imgsz=640

# Run local training
python scripts/train.py --config configs/train_local.yaml
```

### 2. Explorer HPC Setup

```bash
# SSH into Explorer
ssh <your_user>@explorer.rc.northeastern.edu

# Clone repo to your work directory
cd /work/$USER
git clone <your-repo-url> && cd yolo-multigpu

# Setup conda environment (one-time)
bash slurm/setup_env.sh

# Stage dataset to scratch (fast I/O)
cp -r data/coco128 /scratch/$USER/datasets/coco128

# Submit multi-GPU training job
sbatch slurm/train_multigpu.sbatch
```

### 3. Monitor Training

```bash
# Check job status
squeue -u $USER

# View live logs
tail -f runs/explorer/train/*/results.csv

# TensorBoard (from a compute node or via port forwarding)
tensorboard --logdir runs/explorer/
```

### 4. Post-Training

```bash
# Pull best weights back to local machine
scp explorer:/work/$USER/yolo-multigpu/runs/explorer/train/*/weights/best.pt ./runs/

# Evaluate locally
python scripts/evaluate.py --weights runs/best.pt --data configs/data.yaml

# Export
python scripts/export_model.py --weights runs/best.pt --format onnx
```

## Pipeline Overview

```
LOCAL (MacBook M5 / MPS)              EXPLORER HPC (Multi-GPU / DDP)
─────────────────────────              ─────────────────────────────
1. Prepare dataset (subset)            1. git pull
2. Debug train.py (1-2 epochs)         2. Activate conda env
3. Verify metrics & predictions        3. Stage full data → /scratch
4. git push                            4. sbatch train_multigpu.sbatch
         │                             5. Monitor: squeue / TensorBoard
         │    git push / scp           6. Collect best weights
         └──────────────►──────────────┘
                                                │
                                    scp best.pt │
                              ◄─────────────────┘
                    Local evaluation & export
```

## Device Auto-Detection

`train.py` automatically selects the right device:

| Environment        | Device Setting    | How It Works                     |
|--------------------|-------------------|----------------------------------|
| MacBook (MPS)      | `mps`             | Apple Silicon GPU                |
| Explorer (1 GPU)   | `0`               | Single CUDA GPU                  |
| Explorer (N GPUs)  | `[0,1,...,N-1]`   | DDP via torchrun (Ultralytics)   |
| Fallback           | `cpu`             | CPU-only                         |

## Notes

- **Ultralytics handles DDP internally** — no manual `torchrun` needed; just pass `device=[0,1,2,3]`.
- **MPS limitations**: Some ops may fall back to CPU silently. Use local runs for debugging only.
- **Data I/O on Explorer**: Always stage data to `/scratch` for fast read speeds during training.
- **Logging**: Ultralytics logs to `runs/` by default. Enable W&B with `pip install wandb` + `wandb login`.
