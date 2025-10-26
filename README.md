# YOLOv10/11/12 Evaluation Framework

This project provides a comprehensive evaluation framework for YOLOv10, YOLOv11, and YOLOv12 object detection models in their nano (n), small (s), and medium (m) variants. The framework supports both inference and evaluation on the COCO dataset using ONNX runtime.

1. Developed a comprehensive evaluation framework for 9 YOLO variants (v10/11/12), enabling systematic performance assessment on COCO dataset with automated mAP and precision-recall metrics calculation
2. Implemented ONNX runtime optimization for YOLO object detection models, streamlining inference across multiple architectures (nano/small/medium) while maintaining model accuracy and performance
3. Orchestrated an end-to-end evaluation pipeline integrating multi-model inference, COCO-format conversion, and automated metric generation, enabling efficient batch processing of large-scale datasets

## Features

- Support for 9 YOLO models:
  - YOLOv10 (n/s/m variants)
  - YOLOv11 (n/s/m variants)
  - YOLOv12 (n/s/m variants)
- ONNX runtime inference
- COCO dataset evaluation
- Batch processing support
- Detailed performance metrics

## Project Structure

```
yolov10+11+12/
├── demo_onnx.py           # Inference script for object detection
├── eval_onnx.py          # Evaluation script on COCO dataset
├── generate_pred_json.py  # Converts predictions to COCO format
├── cal_mAP.py            # Calculates mAP and other metrics
├── test.sh               # Script for running inference
└── eval.sh               # Script for running evaluation
```

## Prerequisites

1. Python packages:
```bash
pip install numpy opencv-python onnxruntime pycocotools
```

2. COCO validation dataset:
```bash
# Download COCO validation images
wget http://images.cocodataset.org/zips/val2017.zip

# Download COCO annotations
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip
```

3. YOLO ONNX models:
   - Place the ONNX models in their respective directories:
     - `yolov10n/yolov10n.onnx`
     - `yolov10s/yolov10s.onnx`
     - `yolov10m/yolov10m.onnx`
     - `yolo11n/yolo11n.onnx`
     - `yolo11s/yolo11s.onnx`
     - `yolo11m/yolo11m.onnx`
     - `yolo12n/yolo12n.onnx`
     - `yolo12s/yolo12s.onnx`
     - `yolo12m/yolo12m.onnx`

## Usage

### 1. Object Detection (Inference)

Run inference on images in the `data` directory:

```bash
./test.sh
```

This will process images using all 9 YOLO models and save results in the `test` directory.

Parameters:
- `--opts_dir`: Output directory for results
- `--model_file`: Path to ONNX model
- `--test_path`: Path to test images

### 2. Model Evaluation

Evaluate models on COCO validation set:

```bash
./eval.sh
```

The evaluation process consists of three steps:

1. **Detection** (`eval_onnx.py`):
   - Runs object detection on COCO validation images
   - Parameters:
     - `--conf_thres`: Confidence threshold (default: 0.001)
     - `--iou_thres`: IOU threshold (default: 0.7)
     - `--model_file`: Path to ONNX model
     - `--opts_dir`: Output directory
     - `--test_path`: Path to validation images

2. **JSON Generation** (`generate_pred_json.py`):
   - Converts detection results to COCO format
   - Parameters:
     - `--img`: Path to validation images
     - `--an`: Path to detection results
     - `--outfile`: Output JSON file

3. **Metrics Calculation** (`cal_mAP.py`):
   - Calculates mAP and other metrics
   - Parameters:
     - `--gt_file`: Path to COCO ground truth annotations
     - `--pred_file`: Path to prediction JSON file
     - `--metrics_file`: Output metrics file

## Output Structure

```
eval/
├── yolov10n_onnx_coco_res/
│   ├── txt_res/          # Detection results in text format
│   ├── output.json       # COCO format predictions
│   └── metrics.txt       # Evaluation metrics
├── yolov10s_onnx_coco_res/
...
└── yolo12m_onnx_coco_res/

test/
├── yolov10n_onnx_res/    # Inference results for YOLOv10-nano
├── yolov10s_onnx_res/    # Inference results for YOLOv10-small
...
└── yolo12m_onnx_res/     # Inference results for YOLOv12-medium
```

## Evaluation Metrics

The framework calculates the following metrics:
- Mean Average Precision (mAP) at IoU=0.50:0.95
- Average Precision (AP) at various IoU thresholds
- Average Recall (AR) for different numbers of detections
- Per-category performance metrics

## Notes

- The evaluation uses a confidence threshold of 0.001 and IoU threshold of 0.7 by default
- Results are saved in both text and COCO JSON format for compatibility
- Each model variant has its own output directory for organized result management

## License

This project uses YOLO models. Please refer to their respective licenses for usage terms.
