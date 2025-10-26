#### onnx #### 
### 10n
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolov10n/yolov10n.onnx \
--opts_dir ./eval/yolov10n_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolov10n_onnx_coco_res/txt_res \
--outfile ./eval/yolov10n_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolov10n_onnx_coco_res/output.json \
--metrics_file ./eval/yolov10n_onnx_coco_res/metrics.txt

### 10s
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolov10s/yolov10s.onnx \
--opts_dir ./eval/yolov10s_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolov10s_onnx_coco_res/txt_res \
--outfile ./eval/yolov10s_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolov10s_onnx_coco_res/output.json \
--metrics_file ./eval/yolov10s_onnx_coco_res/metrics.txt

### 10m
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolov10m/yolov10m.onnx \
--opts_dir ./eval/yolov10m_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolov10m_onnx_coco_res/txt_res \
--outfile ./eval/yolov10m_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolov10m_onnx_coco_res/output.json \
--metrics_file ./eval/yolov10m_onnx_coco_res/metrics.txt

### 11n
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo11n/yolo11n.onnx \
--opts_dir ./eval/yolo11n_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo11n_onnx_coco_res/txt_res \
--outfile ./eval/yolo11n_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo11n_onnx_coco_res/output.json \
--metrics_file ./eval/yolo11n_onnx_coco_res/metrics.txt

### 11s
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo11s/yolo11s.onnx \
--opts_dir ./eval/yolo11s_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo11s_onnx_coco_res/txt_res \
--outfile ./eval/yolo11s_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo11s_onnx_coco_res/output.json \
--metrics_file ./eval/yolo11s_onnx_coco_res/metrics.txt

### 11 m

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo11m/yolo11m.onnx \
--opts_dir ./eval/yolo11m_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo11m_onnx_coco_res/txt_res \
--outfile ./eval/yolo11m_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo11m_onnx_coco_res/output.json \
--metrics_file ./eval/yolo11m_onnx_coco_res/metrics.txt


### 12 n 

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo12n/yolo12n.onnx \
--opts_dir ./eval/yolo12n_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo12n_onnx_coco_res/txt_res \
--outfile ./eval/yolo12n_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo12n_onnx_coco_res/output.json \
--metrics_file ./eval/yolo12n_onnx_coco_res/metrics.txt

### 12s

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo12s/yolo12s.onnx \
--opts_dir ./eval/yolo12s_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo12s_onnx_coco_res/txt_res \
--outfile ./eval/yolo12s_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo12s_onnx_coco_res/output.json \
--metrics_file ./eval/yolo12s_onnx_coco_res/metrics.txt


### 12 m 

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo12m/yolo12m.onnx \
--opts_dir ./eval/yolo12m_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo12m_onnx_coco_res/txt_res \
--outfile ./eval/yolo12m_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo12m_onnx_coco_res/output.json \
--metrics_file ./eval/yolo12m_onnx_coco_res/metrics.txt

#### onnx #### 


### 10n
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolov10n/yolov10n.onnx \
--opts_dir ./eval/yolov10n_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolov10n_onnx_coco_res/txt_res \
--outfile ./eval/yolov10n_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolov10n_onnx_coco_res/output.json \
--metrics_file ./eval/yolov10n_onnx_coco_res/metrics.txt

### 10s
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolov10s/yolov10s.onnx \
--opts_dir ./eval/yolov10s_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolov10s_onnx_coco_res/txt_res \
--outfile ./eval/yolov10s_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolov10s_onnx_coco_res/output.json \
--metrics_file ./eval/yolov10s_onnx_coco_res/metrics.txt

### 10m
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolov10m/yolov10m.onnx \
--opts_dir ./eval/yolov10m_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolov10m_onnx_coco_res/txt_res \
--outfile ./eval/yolov10m_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolov10m_onnx_coco_res/output.json \
--metrics_file ./eval/yolov10m_onnx_coco_res/metrics.txt

### 11n
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo11n/yolo11n.onnx \
--opts_dir ./eval/yolo11n_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo11n_onnx_coco_res/txt_res \
--outfile ./eval/yolo11n_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo11n_onnx_coco_res/output.json \
--metrics_file ./eval/yolo11n_onnx_coco_res/metrics.txt

### 11s
python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo11s/yolo11s.onnx \
--opts_dir ./eval/yolo11s_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo11s_onnx_coco_res/txt_res \
--outfile ./eval/yolo11s_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo11s_onnx_coco_res/output.json \
--metrics_file ./eval/yolo11s_onnx_coco_res/metrics.txt

### 11 m

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo11m/yolo11m.onnx \
--opts_dir ./eval/yolo11m_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo11m_onnx_coco_res/txt_res \
--outfile ./eval/yolo11m_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo11m_onnx_coco_res/output.json \
--metrics_file ./eval/yolo11m_onnx_coco_res/metrics.txt


### 12 n 

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo12n/yolo12n.onnx \
--opts_dir ./eval/yolo12n_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo12n_onnx_coco_res/txt_res \
--outfile ./eval/yolo12n_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo12n_onnx_coco_res/output.json \
--metrics_file ./eval/yolo12n_onnx_coco_res/metrics.txt

### 12s

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo12s/yolo12s.onnx \
--opts_dir ./eval/yolo12s_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo12s_onnx_coco_res/txt_res \
--outfile ./eval/yolo12s_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo12s_onnx_coco_res/output.json \
--metrics_file ./eval/yolo12s_onnx_coco_res/metrics.txt


### 12 m 

python3 eval_onnx.py \
--conf_thres 0.001 \
--iou_thres 0.7 \
--model_file ./yolo12m/yolo12m.onnx \
--opts_dir ./eval/yolo12m_onnx_coco_res \
--test_path datasets/coco/images/val2017

python3 generate_pred_json.py \
--img datasets/coco/images/val2017 \
--an ./eval/yolo12m_onnx_coco_res/txt_res \
--outfile ./eval/yolo12m_onnx_coco_res/output.json 

python3 cal_mAP.py \
--gt_file datasets/coco/annotations/instances_val2017.json \
--pred_file ./eval/yolo12m_onnx_coco_res/output.json \
--metrics_file ./eval/yolo12m_onnx_coco_res/metrics.txt
