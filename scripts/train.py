#!/usr/bin/env python3
"""
Unified YOLOv8 Training Script
===============================
Supports:
  - Local MPS (Apple Silicon)
  - Single CUDA GPU
  - Multi-GPU DDP (Ultralytics handles torchrun internally)
  - CPU fallback

Usage:
  # Local (auto-detects MPS)
  python scripts/train.py --config configs/train_local.yaml

  # Explorer (auto-detects multi-GPU, or uses config device list)
  python scripts/train.py --config configs/train_explorer.yaml

  # Override any config param via CLI
  python scripts/train.py --config configs/train_local.yaml --epochs 10 --batch 16
"""

import argparse
import platform
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def detect_device(config_device=None):
    """
    Auto-detect the best available device.

    Priority:
      1. If config specifies a device, validate and use it.
      2. Multi-GPU CUDA (if available and >1 GPU)
      3. Single CUDA GPU
      4. Apple MPS
      5. CPU fallback

    Returns:
        device: str or list — compatible with Ultralytics YOLO device arg.
    """
    # If config explicitly sets device, respect it
    if config_device is not None:
        if isinstance(config_device, list):
            # Multi-GPU: validate each GPU ID exists
            n_gpus = torch.cuda.device_count()
            valid_ids = [d for d in config_device if d < n_gpus]
            if len(valid_ids) > 0:
                print(f"[Device] Using config-specified GPUs: {valid_ids}")
                return valid_ids
            else:
                print(f"[Device] Config requested GPUs {config_device}, but only {n_gpus} available. Falling back.")
        elif config_device == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                print("[Device] Using MPS (Apple Silicon)")
                return "mps"
            else:
                print("[Device] MPS requested but not available. Falling back.")
        elif config_device == "cpu":
            print("[Device] Using CPU (as specified)")
            return "cpu"
        elif isinstance(config_device, int):
            if torch.cuda.is_available() and config_device < torch.cuda.device_count():
                print(f"[Device] Using single GPU: {config_device}")
                return config_device
            else:
                print(f"[Device] GPU {config_device} not available. Falling back.")

    # Auto-detect
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        if n_gpus > 1:
            device = list(range(n_gpus))
            print(f"[Device] Auto-detected {n_gpus} CUDA GPUs: {device}")
            return device
        else:
            print(f"[Device] Auto-detected 1 CUDA GPU: {torch.cuda.get_device_name(0)}")
            return 0
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[Device] Auto-detected MPS (Apple Silicon)")
        return "mps"
    else:
        print("[Device] No GPU found. Using CPU.")
        return "cpu"


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def parse_args():
    """Parse command-line arguments. CLI args override config file values."""
    parser = argparse.ArgumentParser(description="YOLOv8 Training (Local + HPC)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")

    # Override any config parameter via CLI
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", type=str, default=None,
                        help="Device override: 'mps', 'cpu', '0', '0,1,2,3'")
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--workers", type=int, default=None)

    return parser.parse_args()


def parse_device_str(device_str: str):
    """Parse device string from CLI, e.g. '0,1,2,3' → [0,1,2,3], 'mps' → 'mps'."""
    if device_str is None:
        return None
    if device_str in ("mps", "cpu"):
        return device_str
    if "," in device_str:
        return [int(d.strip()) for d in device_str.split(",")]
    try:
        return int(device_str)
    except ValueError:
        return device_str


def main():
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # CLI overrides
    if args.model is not None:
        config["model"] = args.model
    if args.data is not None:
        config["data"] = args.data
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch is not None:
        config["batch"] = args.batch
    if args.imgsz is not None:
        config["imgsz"] = args.imgsz
    if args.project is not None:
        config["project"] = args.project
    if args.name is not None:
        config["name"] = args.name
    if args.workers is not None:
        config["workers"] = args.workers

    # Device handling
    cli_device = parse_device_str(args.device)
    config_device = cli_device if cli_device is not None else config.get("device")
    device = detect_device(config_device)
    config["device"] = device

    # Print summary
    print("\n" + "=" * 60)
    print("YOLOv8 Training Configuration")
    print("=" * 60)
    print(f"  Platform:  {platform.system()} {platform.machine()}")
    print(f"  Python:    {sys.version.split()[0]}")
    print(f"  PyTorch:   {torch.__version__}")
    print(f"  Model:     {config.get('model')}")
    print(f"  Data:      {config.get('data')}")
    print(f"  Epochs:    {config.get('epochs')}")
    print(f"  Batch:     {config.get('batch')}")
    print(f"  Image sz:  {config.get('imgsz')}")
    print(f"  Device:    {device}")
    print(f"  Project:   {config.get('project')}")
    if args.resume:
        print(f"  Resume:    True")
    print("=" * 60 + "\n")

    # Load model
    model = YOLO(config["model"])

    # Extract training params (remove non-train keys)
    train_params = {k: v for k, v in config.items() if k != "model"}

    # Resume support
    if args.resume:
        train_params["resume"] = True

    # Train
    results = model.train(**train_params)

    # Print final results
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"  Best weights: {Path(config.get('project', 'runs')) / config.get('name', 'train') / 'weights' / 'best.pt'}")
    print(f"  Results CSV:  {Path(config.get('project', 'runs')) / config.get('name', 'train') / 'results.csv'}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
