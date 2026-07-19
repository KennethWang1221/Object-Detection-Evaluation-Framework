import argparse
import cv2
import os
import numpy as np
import onnxruntime
import time

DEBUG = True
dfl_weight = np.load('dfl_yolov10_11_12_weights.npy')

classes_names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def colors(i, bgr=False):
    hex_colors = ('FF3838', 'FF9D97', 'FF701F', 'FFB21D', 'CFD231', '48F90A', '92CC17', '3DDB86', '1A9334', '00D4BB',
                  '2C99A8', '00C2FF', '344593', '6473FF', '0018EC', '8438FF', '520085', 'CB38FF', 'FF95C8', 'FF37C7')
    palette = [tuple(int(h[i:i+2], 16) for i in (0, 2, 4)) for h in hex_colors]
    n = len(palette)
    c = palette[int(i) % n]
    return (c[2], c[1], c[0]) if bgr else c

def make_anchors(feats, strides, grid_cell_offset=0.5):
        """Generate anchors from features."""
        anchor_points, stride_tensor = [], []
        assert feats is not None
        for i, stride in enumerate(strides):
            h, w = feats[i].shape[2:] if isinstance(feats, list) else (int(feats[i][0]), int(feats[i][1]))
            sx = np.arange(w) + grid_cell_offset  # shift x
            sy = np.arange(h) + grid_cell_offset  # shift y
            sy, sx = np.meshgrid(sy, sx, indexing="ij")
            anchor_points.append(np.stack((sx, sy), -1).reshape(-1, 2))
            stride_tensor.append(np.full((h * w, 1), stride))
        return np.concatenate(anchor_points), np.concatenate(stride_tensor)

def dist2bbox(distance, anchor_points, xywh=True, dim=1):
    """Transform distance(ltrb) to box(xywh or xyxy)."""
    lt, rb = np.split(distance, 2, axis=dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return np.concatenate((c_xy, wh), axis=dim)  # xywh bbox
    return np.concatenate((x1y1, x2y2), axis=dim)  # xyxy bbox

def decode_bboxes(bboxes, anchors, xywh=True):
    """Decode bounding boxes."""
    end2end = False
    xyxy = False
    return dist2bbox(bboxes, anchors, xywh=True and not (end2end or xyxy), dim=1)

def sigmoid(x):
    """Sigmoid activation function."""
    return 1 / (1 + np.exp(-x))

def xywh2xyxy(x):
    original_shape = x.shape
    boxes = x.reshape(-1, 4)
    y = np.copy(boxes)
    xy = boxes[:, 0:2]  # center x, center y
    wh = boxes[:, 2:4] / 2  # half width, half height
    y[:, 0:2] = xy - wh  # top-left x1, y1
    y[:, 2:4] = xy + wh  # bottom-right x2, y2
    return y.reshape(original_shape)

def xyxy2ltwh(x):
    """
    Convert nx4 bounding boxes from [x1, y1, x2, y2] to [x1, y1, w, h], where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray | torch.Tensor): The input tensor with the bounding boxes coordinates in the xyxy format

    Returns:
        y (np.ndarray | torch.Tensor): The bounding box coordinates in the xyltwh format.
    """
    original_shape = x.shape
    boxes = x.reshape(-1, 4)
    y = np.copy(boxes)
    y[:, 2] = boxes[:, 2] - boxes[:, 0]  # width
    y[:, 3] = boxes[:, 3] - boxes[:, 1]  # height
    return y.reshape(original_shape)

def ltwh2xyxy(x):
    """
    Convert bounding box from [x1, y1, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray | torch.Tensor): The input image.

    Returns:
        (np.ndarray | torch.Tensor): The xyxy coordinates of the bounding boxes.
    """
    original_shape = x.shape
    boxes = x.reshape(-1, 4)
    y = np.copy(boxes)
    y[:, 2] = boxes[:, 2] + boxes[:, 0]  # x2 = x1 + width
    y[:, 3] = boxes[:, 3] + boxes[:, 1]  # y2 = y1 + height
    return y.reshape(original_shape)

def ltwh2xywh(x):
    """
    Convert nx4 boxes from [x1, y1, w, h] to [x, y, w, h] where xy1=top-left, xy=center.

    Args:
        x (torch.Tensor): the input tensor

    Returns:
        y (np.ndarray | torch.Tensor): The bounding box coordinates in the xywh format.
    """
    original_shape = x.shape
    boxes = x.reshape(-1, 4)
    y = np.copy(boxes)
    y[:, 0] = boxes[:, 0] + boxes[:, 2] / 2  # center x
    y[:, 1] = boxes[:, 1] + boxes[:, 3] / 2  # center y
    return y.reshape(original_shape)

def nms(boxes, scores, iou_threshold):
    x1 = boxes[:, 0] 
    y1 = boxes[:, 1] 
    x2 = boxes[:, 2] 
    y2 = boxes[:, 3] 
    areas = (x2 - x1 + 1) * (y2 - y1 + 1) 

    scores_order = scores.argsort()[::-1] 

    keep = []
    while scores_order.size > 0:
        i = scores_order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[scores_order[1:]]) 
        yy1 = np.maximum(y1[i], y1[scores_order[1:]]) 
        xx2 = np.minimum(x2[i], x2[scores_order[1:]]) 
        yy2 = np.minimum(y2[i], y2[scores_order[1:]]) 

        w = np.maximum(0.0, xx2 - xx1 + 1) 
        h = np.maximum(0.0, yy2 - yy1 + 1) 
        inter = w * h 

        iou = inter / (areas[i] + areas[scores_order[1:]] - inter) 
        
        temp = np.where(iou <= iou_threshold)[0] + 1 
        scores_order = scores_order[temp] 

    return np.array(keep)

def non_max_suppression(
    prediction,
    conf_thres=0.25,
    iou_thres=0.7,
    agnostic=False,
):
    """Non-Maximum Suppression (NMS) on inference results to reject overlapping bounding boxes

    Returns:
         list of detections, on (n,6) tensor per image [xyxy, conf, cls]
    """
    bs = prediction.shape[0]  # batch size (BCN, i.e. 1,84,6300)
    nc = 0
    nc = nc or (prediction.shape[1] - 4)  # number of classes: 80
    nm = prediction.shape[1] - nc - 4  # number of masks
    mi = 4 + nc  # mask start index
    xc = np.amax(prediction[:, 4:mi], axis=1) > conf_thres  # candidates
    multi_label = False # &= nc > 1  # multiple labels per box (adds 0.5ms/img)
    max_det=300
    max_nms = 30000 # maximum number of boxes into nms
    max_wh = 7680 # (pixels) maximum box width and height
    end2end = False
    classes = None
    in_place = True
    rotated = False

    if prediction.shape[-1] == 6 or end2end:  # end-to-end model (BNC, i.e. 1,300,6)
        output = [pred[pred[:, 4] > conf_thres][:max_det] for pred in prediction]
        if classes is not None:
            output = [pred[(pred[:, 5:6] == classes).any(1)] for pred in output]
        return output
    
    prediction = prediction.transpose(0,2,1)  # shape((1,84,6300) to shape(1,6300,84))
    prediction[:, :, :4] = xywh2xyxy(prediction[:, :, :4])  # xywh to xyxy

    output = [np.zeros((0, 6+nm))] * bs 

    for xi, x in enumerate(prediction):  
        # Apply constraints
        x = x[xc[xi]]  
        # If none remain process next image
        if not x.shape[0]:
            continue

        box = x[:, :4]
        cls = x[:, 4:4+nc]
        mask = x[:, 4+nc:4+nc+nm]

        conf = np.max(cls, axis=1, keepdims=True) # conf = x[:, 5:].max(axis=1)
        j = np.argmax(cls, axis=1).reshape(-1, 1) # j = np.argmax(x[:, 5:], axis=1) 
        x = np.concatenate((box, conf, j.astype(np.float32), mask), axis=1)
        x = x[conf.ravel() > conf_thres]

        n = x.shape[0]  # number of boxes

        if not n:  # no boxes
            continue

        if n > max_nms:  # excess boxes
            x = x[np.argsort(x[:, 4])[::-1][:max_nms]]  # sort by confidence and remove excess boxes x = x[x[:, 4].argsort()[::-1][:max_nms]] 

        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        scores = x[:, 4]  # scores
        boxes = x[:, :4] + c  # boxes (offset by class)

        i = nms(boxes, scores, iou_thres)  
        
        i = i[:max_det]
        output[xi] = x[i]
    return output

def letterbox(image, new_shape=(384, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32):
    labels = {}
    img = labels.get("img") if image is None else image
    shape = img.shape[:2]  # current shape [height, width]
    new_shape = labels.pop("rect_shape", new_shape)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)
    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scale_fill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    if center:
        dw /= 2  # divide padding into 2 sides
        dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        if img.ndim == 2:
            img = img[:, :, None]

    top, bottom = int(round(dh - 0.1)) if center else 0, int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)) if center else 0, int(round(dw + 0.1))
    h, w, c = img.shape
    if c == 3:
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    else:  # multispectral
        pad_img = np.full((h + top + bottom, w + left + right, c), fill_value=114, dtype=img.dtype)
        pad_img[top : top + h, left : left + w] = img
        img = pad_img

    return img


def preprocess_detect(img0, file_path, cropped_results_path):
    ori_file_name = file_name =  os.path.splitext(os.path.basename(file_path))[0] 
    ori_image = img0.copy()
    
    LETTERBOX = True
    if LETTERBOX:
        im = letterbox(img0)
    else:
        im = cv2.resize(img0, ((640, 384)))

    if DEBUG:
        cropped_path = os.path.join(cropped_results_path, '{}.png'.format(ori_file_name)) 
        cv2.imwrite(cropped_path,im)
    
    im = np.expand_dims(im,axis=0)
    im = np.transpose(im, (0, 3, 1, 2))  # NHWC to NCHW
    im= im / 255.0  # Normalize
    im = im.astype(np.float32)

    return im, ori_image, ori_file_name

def inference_detect(model, im_preprocess, ori_file_name, inference_input_tensor_path=None, inference_opt_tensor_path=None):
    file_name = os.path.splitext(os.path.basename(ori_file_name))[0]
    result = model.run(None, {model.get_inputs()[0].name: im_preprocess})
    return result
    
def build_onnx_model(model_file):
    providers =  ['CPUExecutionProvider']
    session_detect = onnxruntime.InferenceSession(model_file, providers=providers )
    return session_detect

def clip_boxes(boxes, shape):
    """
    Takes a list of bounding boxes and a shape (height, width) and clips the bounding boxes to the shape.

    Args:
        boxes (torch.Tensor): The bounding boxes to clip.
        shape (tuple): The shape of the image.

    Returns:
        (torch.Tensor | numpy.ndarray): The clipped boxes.
    """
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])  # x1, x2
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])  # y1, y2
    return boxes

def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None, padding=True, xywh=False):
    """
    Rescales bounding boxes (in the format of xyxy by default) from the shape of the image they were originally
    specified in (img1_shape) to the shape of a different image (img0_shape).

    Args:
        img1_shape (tuple): The shape of the image that the bounding boxes are for, in the format of (height, width).
        boxes (torch.Tensor): the bounding boxes of the objects in the image, in the format of (x1, y1, x2, y2)
        img0_shape (tuple): the shape of the target image, in the format of (height, width).
        ratio_pad (tuple): a tuple of (ratio, pad) for scaling the boxes. If not provided, the ratio and pad will be
            calculated based on the size difference between the two images.
        padding (bool): If True, assuming the boxes is based on image augmented by yolo style. If False then do regular
            rescaling.
        xywh (bool): The box format is xywh or not, default=False.

    Returns:
        boxes (torch.Tensor): The scaled bounding boxes, in the format of (x1, y1, x2, y2)
    """
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (
            round((img1_shape[1] - img0_shape[1] * gain) / 2 - 0.1),
            round((img1_shape[0] - img0_shape[0] * gain) / 2 - 0.1),
        )  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    if padding:
        boxes[:, 0] -= pad[0]  # x1 padding
        boxes[:, 1] -= pad[1]  # y1 padding
        if not xywh:
            boxes[:, 2] -= pad[0]  # x2 padding
            boxes[:, 3] -= pad[1]  # y2 padding
    boxes[:, :4] /= gain
    return clip_boxes(boxes, img0_shape)

def xyxy2xywh(x):
    # Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] where xy1=top-left, xy2=bottom-right
    original_shape = x.shape
    boxes = x.reshape(-1, 4)
    y = np.copy(boxes)
    y[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2  # x center
    y[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2  # y center
    y[:, 2] = boxes[:, 2] - boxes[:, 0]  # width
    y[:, 3] = boxes[:, 3] - boxes[:, 1]  # height
    return y.reshape(original_shape)

def box_label(im, line_width, box, label='', color=(128, 128, 128), txt_color=(255, 255, 255)):
    
    lw = 2 # line_width or max(round(sum(im.shape) / 2 * 0.003), 2)
    p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
    cv2.rectangle(im, p1, p2, color, thickness=lw, lineType=cv2.LINE_AA)
    if label:
        tf = 1 # max(lw - 1, 1)  # font thickness
        sf = 0.6666666666666666 # lw / 3
        w, h = cv2.getTextSize(label, 0, fontScale=sf, thickness=tf)[0]  # text width, height
        h += 3  # add pixels to pad text
        outside = p1[1] >= h  # label fits outside box
        if p1[0] > im.shape[1] - w:  # shape is (h, w), check if label extend beyond right side of image
            p1 = im.shape[1] - w, p1[1]
        p2 = p1[0] + w, p1[1] - h if outside else p1[1] + h
        cv2.rectangle(im, p1, p2, color, -1, cv2.LINE_AA)  # filled
        cv2.putText(im,
                    label, (p1[0], p1[1] - 2 if outside else p1[1] + h - 1),
                    0,
                    sf,
                    txt_color,
                    thickness=tf,
                    lineType=cv2.LINE_AA)

    return np.asarray(im)


def postprocess(args, output_con, im, im0s, conf_thres, iou_thres, agnostic, ori_file_name, image_results_path, txt_results_path):
    no = 144  # 64 box channels (4 sides * 16 bins) + 80 class channels
    stride = [8, 16, 32]  # three detection grids: 48x80, 24x40, 12x20 for 384x640 input
    nc = 80  # COCO class count
    reg_max = 16  # DFL bins per box side
    max_det=300
    file_name = os.path.splitext(os.path.basename(ori_file_name))[0]
    image_path = os.path.join(image_results_path, '{}.png'.format(file_name)) 
    txt_path = os.path.join(txt_results_path, '{}.txt'.format(file_name)) 

    shape = output_con[0].shape  # BCHW: (1, 144, 48, 80) for yolov10s.onnx
    x_cat = np.concatenate([xi.reshape(shape[0], no, -1) for xi in output_con], axis=2)
    anchors, strides = (arr.T for arr in make_anchors(output_con, stride, 0.5))
    box, cls = np.split(x_cat, [reg_max * 4], axis=1)
    box = box.reshape(1, reg_max*4, 5040)  # 5040 = 48*80 + 24*40 + 12*20 grid points
    cls = cls.reshape(1, nc, 5040)
    b, _, a = box.shape  # batch, channels, anchors
    box = box.reshape(b, 4, 16, a)
    box = box.transpose(0, 2, 1, 3)
    softmax_box = np.exp(box) / np.sum(np.exp(box), axis=1, keepdims=True)
    bin_probs = softmax_box.transpose(0, 2, 3, 1)  # (B, 4, anchors, 16 bins)
    conv_res = bin_probs @ dfl_weight.squeeze()  # DFL bins -> l/t/r/b distances
    dbox = decode_bboxes(conv_res, np.expand_dims(anchors, 0)) * strides  # grid units -> input-image pixels
    cls_sigmoid = sigmoid(cls)
    preds = np.concatenate((dbox, cls_sigmoid), axis=1)

    preds = non_max_suppression(preds, conf_thres, iou_thres, agnostic)
    for i, det in enumerate(preds):
        im0 = im0s.copy() 
        gn = np.array([im0.shape[1], im0.shape[0], im0.shape[1], im0.shape[0]])
        if len(det):
            # Rescale boxes from img_size to im0 size
            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0s.shape).round()

            for c in np.unique(det[:, -1]):
                n = np.sum(det[:, -1] == c)  # detections per class
            
            for *xyxy, conf, cls in reversed(det):
                c = int(cls)  # integer class
                # detect_cls = classes_names[c]
                # xywh = (xyxy2xywh(np.array(xyxy).reshape(1, 4)) / gn).reshape(-1).tolist()  # normalized xywh
                line = (cls, *xyxy, conf)  # label format
                temp_info = ('%g ' * len(line)).rstrip() % line + '\n'
                temp_info = classes_names[c] + ":" + temp_info
                if DEBUG:
                    with open(txt_path, 'a') as f:
                        f.write(temp_info)
                
                label = (f'{classes_names[c]} {conf:.2f}')
                im0 = box_label(im0, 3, xyxy, label, color=colors(c, True), txt_color=(255, 255, 255))
        if DEBUG:
            cv2.imwrite(image_path, im0)
    return im0 

def main(**args):
    if not os.path.exists(args['opts_dir']): os.makedirs(args['opts_dir'])
    mp4_res = os.path.join(args['opts_dir'], '{}.mp4'.format(os.path.basename(args['opts_dir'])))
    video_frames = os.path.join(args['opts_dir'], 'video_frames') 
    inference_opt_tensor_path = os.path.join(args['opts_dir'], 'inference_opt_tensor')
    image_results_path = os.path.join(args['opts_dir'], 'image_res') 
    crop_results_path = os.path.join(args['opts_dir'], 'crop_res') 
    txt_results_path = os.path.join(args['opts_dir'], 'txt_res') 
    inference_input_tensor_path = os.path.join(args['opts_dir'], 'inference_input_tensor')
    
    if DEBUG:
        if not os.path.exists(inference_opt_tensor_path): os.makedirs(inference_opt_tensor_path)
        if not os.path.exists(image_results_path): os.makedirs(image_results_path)
        if not os.path.exists(txt_results_path): os.makedirs(txt_results_path)
        if not os.path.exists(inference_input_tensor_path): os.makedirs(inference_input_tensor_path)
        if not os.path.exists(video_frames): os.makedirs(video_frames)
        if not os.path.exists(crop_results_path): os.makedirs(crop_results_path)

    capture = cv2.VideoCapture(args['video_path'])
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = fps = int(capture.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(* 'mp4v')
    visual_writer = cv2.VideoWriter(mp4_res, fourcc, fps, (width, height))
    frame_id = 0
    model = build_onnx_model(args['model_file'])
    video_mode = False
    if video_mode:
        while capture.isOpened():
            ret, frame = capture.read()
            if not ret:
                break

            frame_filename = os.path.join(video_frames, f'frame_{frame_id:04d}.png')
            if DEBUG:
                cv2.imwrite(frame_filename, frame)

            im_preprocess, ori_image, ori_file_name = preprocess_detect(frame, frame_filename, crop_results_path)
            inference_res = inference_detect(model, im_preprocess, ori_file_name, inference_input_tensor_path, inference_opt_tensor_path)
            im = postprocess(args, inference_res, im_preprocess, ori_image, args['conf_thres'], args['iou_thres'], args['agnostic'], ori_file_name, image_results_path, txt_results_path)

            visual_writer.write(im)
            frame_id += 1
            time.sleep(0.1)

        capture.release()
        visual_writer.release()
    else:
        import glob
        file_list = sorted(glob.glob(args['test_path'] + '/*[.png, .jpg]'))
        for index, file in enumerate(file_list):
            print("index:", index, "file:", file)
            ori_file_name = file_name =  os.path.splitext(os.path.basename(file))[0] 
            frame = cv2.imread(file)
            im_preprocess, ori_image, _ = preprocess_detect(frame, ori_file_name, crop_results_path)
            inference_res = inference_detect(model, im_preprocess, ori_file_name, inference_input_tensor_path, inference_opt_tensor_path)
            im = postprocess(args, inference_res, im_preprocess, ori_image, args['conf_thres'], args['iou_thres'], args['agnostic'], ori_file_name, image_results_path, txt_results_path)



if  __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AI demo')
    # Load file
    parser.add_argument("--model_file", type=str,default="yolov10s/yolov10s.onnx", \
                        help='path to NBG model')
    parser.add_argument("--video_path", type=str, default="./test.mp4", \
                        help='path to video')
    parser.add_argument("--test_path", type=str, default="data", \
                        help='path to image folder')

    parser.add_argument("--conf_thres", type=float, default=0.25, \
                        help='conf_thres')
    parser.add_argument("--iou_thres", type=float, default=0.7, \
                        help='iou_thres')
    parser.add_argument('-d', '--device_id',      type=int, default=0,
                        help='specify which device to run inferences')
    parser.add_argument('--agnostic',  action='store_true', default=False,\
                        help='class-agnostic NMS, If True, the model is agnostic to the number of classes, and all classes will be considered as one.')
    # Dirs
    parser.add_argument("--opts_dir", type=str, default="./yolov10s_onnx_coco_res", \
                        help='path of outputs files ')
    argspar = parser.parse_args()    

    print("\n### Test model ###")
    print("> Parameters:")
    for p, v in zip(argspar.__dict__.keys(), argspar.__dict__.values()):
        print('\t{}: {}'.format(p, v))
    print('\n')

    main(**vars(argspar))
