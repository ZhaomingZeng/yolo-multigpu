#!/usr/bin/env python3
"""
YOLOv8 Evaluation & Visualization Script
==========================================
Evaluate a trained model on the validation set and visualize predictions.

Usage:
  python scripts/evaluate.py --weights runs/local/train/weights/best.pt --data configs/data.yaml
  python scripts/evaluate.py --weights runs/explorer/train/weights/best.pt --data configs/data.yaml --save-images
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 Evaluation")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.pt)")
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="Dataset config")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for NMS")
    parser.add_argument("--device", type=str, default=None, help="Device (auto if None)")
    parser.add_argument("--save-images", action="store_true", help="Save prediction visualizations")
    parser.add_argument("--project", type=str, default="runs/evaluate", help="Output directory")
    parser.add_argument("--name", type=str, default="eval", help="Run name")
    return parser.parse_args()


def main():
    args = parse_args()

    # Validate weights
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    # Load model
    print(f"Loading model from {weights_path}...")
    model = YOLO(str(weights_path))

    # Run validation
    print("\nRunning validation...")
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=args.project,
        name=args.name,
    )

    # Print metrics summary
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"  mAP50:       {metrics.box.map50:.4f}")
    print(f"  mAP50-95:    {metrics.box.map:.4f}")
    print(f"  Precision:   {metrics.box.mp:.4f}")
    print(f"  Recall:      {metrics.box.mr:.4f}")
    print("=" * 60)

    # Optionally run predict with visualization
    if args.save_images:
        print("\nGenerating prediction visualizations...")
        results = model.predict(
            source=args.data,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            save=True,
            project=args.project,
            name=f"{args.name}_predictions",
        )
        print(f"Prediction images saved to {args.project}/{args.name}_predictions/")

    return metrics


if __name__ == "__main__":
    main()
