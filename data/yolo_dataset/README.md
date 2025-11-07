# YOLO Dataset

This folder contains the YOLO training dataset used for face detection model training.

## Structure
- `images/` - Training images
- `labels/` - YOLO format annotation files (.txt)

## Usage
This dataset can be used with YOLO training scripts to train custom face detection models.

## Format
Labels are in YOLO format:
```
class_id center_x center_y width height
```

Where coordinates are normalized (0-1) relative to image dimensions.
