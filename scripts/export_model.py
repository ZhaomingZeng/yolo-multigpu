#!/usr/bin/env python3
"""
YOLOv8 Model Export Script
===========================
Export trained weights to deployment formats.

Usage:
  python scripts/export_model.py --weights runs/local/train/weights/best.pt --format onnx
  python scripts/export_model.py --weights runs/best.pt --format coreml
  python scripts/export_model.py --weights runs/best.pt --format all
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

SUPPORTED_FORMATS = {
    "onnx":       {"format": "onnx",       "description": "ONNX (cross-platform, TensorRT-ready)"},
    "torchscript": {"format": "torchscript", "description": "TorchScript (PyTorch deployment)"},
    "coreml":     {"format": "coreml",      "description": "CoreML (Apple devices, macOS/iOS)"},
    "tflite":     {"format": "tflite",      "description": "TFLite (mobile / edge devices)"},
    "engine":     {"format": "engine",      "description": "TensorRT (NVIDIA GPU inference)"},
}


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 Model Export")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.pt)")
    parser.add_argument("--format", type=str, default="onnx",
                        choices=list(SUPPORTED_FORMATS.keys()) + ["all"],
                        help="Export format")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for export")
    parser.add_argument("--half", action="store_true", help="FP16 quantization")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic batch size (ONNX)")
    parser.add_argument("--simplify", action="store_true", help="Simplify ONNX model")
    return parser.parse_args()


def export_model(weights: str, fmt: str, imgsz: int, half: bool, dynamic: bool, simplify: bool):
    """Export model to a single format."""
    info = SUPPORTED_FORMATS[fmt]
    print(f"\nExporting to {info['description']}...")

    model = YOLO(weights)

    export_kwargs = {
        "format": info["format"],
        "imgsz": imgsz,
        "half": half,
    }

    # Format-specific options
    if fmt == "onnx":
        export_kwargs["dynamic"] = dynamic
        export_kwargs["simplify"] = simplify

    result = model.export(**export_kwargs)
    print(f"  Exported: {result}")
    return result


def main():
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    if args.format == "all":
        formats = list(SUPPORTED_FORMATS.keys())
    else:
        formats = [args.format]

    print("=" * 60)
    print("YOLOv8 Model Export")
    print("=" * 60)
    print(f"  Weights: {weights_path}")
    print(f"  Formats: {', '.join(formats)}")
    print(f"  ImgSz:   {args.imgsz}")
    print(f"  FP16:    {args.half}")
    print("=" * 60)

    results = {}
    for fmt in formats:
        try:
            results[fmt] = export_model(
                str(weights_path), fmt, args.imgsz, args.half, args.dynamic, args.simplify
            )
        except Exception as e:
            print(f"  [WARN] Failed to export {fmt}: {e}")
            results[fmt] = None

    print("\n" + "=" * 60)
    print("Export Summary")
    print("=" * 60)
    for fmt, path in results.items():
        status = f"OK → {path}" if path else "FAILED"
        print(f"  {fmt:12s}: {status}")
    print("=" * 60)


if __name__ == "__main__":
    main()
