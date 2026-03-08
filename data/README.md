# Dataset Placement

## COCO128 (Default)

COCO128 is a small 128-image subset of MS COCO, perfect for testing.

### Option 1: Auto-download (easiest)

Ultralytics will auto-download COCO128 on first training run. Just run:

```bash
python scripts/train.py --config configs/train_local.yaml
```

The dataset will be downloaded to this `data/` directory automatically.

### Option 2: Manual download

```bash
# From project root
cd data/
wget https://ultralytics.com/assets/coco128.zip
unzip coco128.zip
rm coco128.zip
```

### Expected structure after download:

```
data/
└── coco128/
    ├── images/
    │   └── train2017/
    │       ├── 000000000009.jpg
    │       ├── 000000000025.jpg
    │       └── ... (128 images)
    └── labels/
        └── train2017/
            ├── 000000000009.txt
            ├── 000000000025.txt
            └── ... (128 label files)
```

## Explorer HPC

On Explorer, stage data to `/scratch` for fast I/O:

```bash
cp -r data/coco128 /scratch/$USER/datasets/coco128
```

Then update `configs/data.yaml` path or let the sbatch script handle it.

## Using a Custom Dataset

1. Organize images and labels in YOLO format (see above structure).
2. Update `configs/data.yaml` with your paths and class names.
3. Re-run training with your config.
