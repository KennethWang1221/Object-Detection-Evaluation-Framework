import os
import json
import numpy as np
from PIL import Image
import argparse


score_thr = 0

def coco80_to_coco91_class(i):  # converts 80-index (val2014) to 91-index (paper)
    # https://tech.amikelive.com/node-718/what-object-categories-labels-are-in-coco-dataset/
    # a = np.loadtxt('data/coco.names', dtype='str', delimiter='\n')
    # b = np.loadtxt('data/coco_paper.names', dtype='str', delimiter='\n')
    # x1 = [list(a[i] == b).index(True) + 1 for i in range(80)]  # darknet to coco
    # x2 = [list(b[i] == a).index(True) if any(b[i] == a) else None for i in range(91)]  # coco to darknet
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
         35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
         64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
    return x[i]

# def xyxy2xywh(x):
#     """
#     Convert bounding box coordinates from (x1, y1, x2, y2) format to (x, y, width, height) format where (x1, y1) is the
#     top-left corner and (x2, y2) is the bottom-right corner.

#     Args:
#         x (np.ndarray | torch.Tensor): The input bounding box coordinates in (x1, y1, x2, y2) format.

#     Returns:
#         y (np.ndarray | torch.Tensor): The bounding box coordinates in (x, y, width, height) format.
#     """
#     assert x.shape[-1] == 4, f"input shape last dimension expected 4 but input shape is {x.shape}"
#     y = np.empty_like(x, dtype=np.float32) # faster than clone/copy
#     y[..., 0] = (x[..., 0] + x[..., 2]) / 2  # x center
#     y[..., 1] = (x[..., 1] + x[..., 3]) / 2  # y center
#     y[..., 2] = x[..., 2] - x[..., 0]  # width
#     y[..., 3] = x[..., 3] - x[..., 1]  # height
#     return y

# def xyxy2xywh(x):
#     """
#     Convert bounding box coordinates from (x1, y1, x2, y2) (left, top, right, bottom) format to 
#     (x, y, width, height) format where (x, y) is the top-left corner.
    
#     Args:
#         x (np.ndarray | torch.Tensor): The input bounding box coordinates in (x1, y1, x2, y2) format.
    
#     Returns:
#         y (np.ndarray | torch.Tensor): The bounding box coordinates in (x, y, width, height) format.
#     """
#     assert x.shape[-1] == 4, f"input shape last dimension expected 4 but input shape is {x.shape}"
#     y = np.empty_like(x, dtype=np.float32)  # faster than clone/copy
#     y[..., 0] = x[..., 0]  # left coordinate remains unchanged
#     y[..., 1] = x[..., 1]  # top coordinate remains unchanged
#     y[..., 2] = x[..., 2] - x[..., 0]  # width = right - left
#     y[..., 3] = x[..., 3] - x[..., 1]  # height = bottom - top
#     return y
def xyxy2ltwh(x):
    """
    Convert nx4 bounding boxes from [x1, y1, x2, y2] to [x1, y1, w, h], where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray | torch.Tensor): The input tensor with the bounding boxes coordinates in the xyxy format

    Returns:
        y (np.ndarray | torch.Tensor): The bounding box coordinates in the xyltwh format.
    """
    y = np.copy(x)
    y[..., 2] = x[..., 2] - x[..., 0]  # width
    y[..., 3] = x[..., 3] - x[..., 1]  # height
    return y

def main():
    parser = argparse.ArgumentParser(description='Ground Truth Generation script')

    parser.add_argument('--img', type=str, default='/home/ai/virtualenv_envir/QAD-783/tk/crop_res', help='Path to image files')
    parser.add_argument('--an', type=str, default = '/home/ai/virtualenv_envir/QAD-783/tk/yolo11s_onnx_coco_res/txt_res', help='annotation folder path')
    parser.add_argument('--outfile', type=str, default='/home/ai/virtualenv_envir/QAD-783/tk/yolo11s_onnx_coco_res/output.json', help='output json name')

    args = parser.parse_args()

    if not os.path.exists(args.img):
        raise FileNotFoundError(f"The specified image path does not exist: {args.img}")
    
    if not os.path.exists(args.an):
        raise FileNotFoundError(f"The specified annotation folder path does not exist: {args.an}")

    folder_path = args.img
    images = []
    annotations = []
    categories = [
        {"supercategory": "person", "id": 1, "name": "person"},
        {"supercategory": "vehicle", "id": 2, "name": "bicycle"},
        {"supercategory": "vehicle", "id": 3, "name": "car"},
        {"supercategory": "vehicle", "id": 4, "name": "motorcycle"},
        {"supercategory": "vehicle", "id": 5, "name": "airplane"},
        {"supercategory": "vehicle", "id": 6, "name": "bus"},
        {"supercategory": "vehicle", "id": 7, "name": "train"},
        {"supercategory": "vehicle", "id": 8, "name": "truck"},
        {"supercategory": "vehicle", "id": 9, "name": "boat"},
        {"supercategory": "outdoor", "id": 10, "name": "traffic light"},
        {"supercategory": "outdoor", "id": 11, "name": "fire hydrant"},
        {"supercategory": "outdoor", "id": 13, "name": "stop sign"},
        {"supercategory": "outdoor", "id": 14, "name": "parking meter"},
        {"supercategory": "outdoor", "id": 15, "name": "bench"},
        {"supercategory": "animal", "id": 16, "name": "bird"},
        {"supercategory": "animal", "id": 17, "name": "cat"},
        {"supercategory": "animal", "id": 18, "name": "dog"},
        {"supercategory": "animal", "id": 19, "name": "horse"},
        {"supercategory": "animal", "id": 20, "name": "sheep"},
        {"supercategory": "animal", "id": 21, "name": "cow"},
        {"supercategory": "animal", "id": 22, "name": "elephant"},
        {"supercategory": "animal", "id": 23, "name": "bear"},
        {"supercategory": "animal", "id": 24, "name": "zebra"},
        {"supercategory": "animal", "id": 25, "name": "giraffe"},
        {"supercategory": "accessory", "id": 27, "name": "backpack"},
        {"supercategory": "accessory", "id": 28, "name": "umbrella"},
        {"supercategory": "accessory", "id": 31, "name": "handbag"},
        {"supercategory": "accessory", "id": 32, "name": "tie"},
        {"supercategory": "accessory", "id": 33, "name": "suitcase"},
        {"supercategory": "sports", "id": 34, "name": "frisbee"},
        {"supercategory": "sports", "id": 35, "name": "skis"},
        {"supercategory": "sports", "id": 36, "name": "snowboard"},
        {"supercategory": "sports", "id": 37, "name": "sports ball"},
        {"supercategory": "sports", "id": 38, "name": "kite"},
        {"supercategory": "sports", "id": 39, "name": "baseball bat"},
        {"supercategory": "sports", "id": 40, "name": "baseball glove"},
        {"supercategory": "sports", "id": 41, "name": "skateboard"},
        {"supercategory": "sports", "id": 42, "name": "surfboard"},
        {"supercategory": "sports", "id": 43, "name": "tennis racket"},
        {"supercategory": "kitchen", "id": 44, "name": "bottle"},
        {"supercategory": "kitchen", "id": 46, "name": "wine glass"},
        {"supercategory": "kitchen", "id": 47, "name": "cup"},
        {"supercategory": "kitchen", "id": 48, "name": "fork"},
        {"supercategory": "kitchen", "id": 49, "name": "knife"},
        {"supercategory": "kitchen", "id": 50, "name": "spoon"},
        {"supercategory": "kitchen", "id": 51, "name": "bowl"},
        {"supercategory": "food", "id": 52, "name": "banana"},
        {"supercategory": "food", "id": 53, "name": "apple"},
        {"supercategory": "food", "id": 54, "name": "sandwich"},
        {"supercategory": "food", "id": 55, "name": "orange"},
        {"supercategory": "food", "id": 56, "name": "broccoli"},
        {"supercategory": "food", "id": 57, "name": "carrot"},
        {"supercategory": "food", "id": 58, "name": "hot dog"},
        {"supercategory": "food", "id": 59, "name": "pizza"},
        {"supercategory": "food", "id": 60, "name": "donut"},
        {"supercategory": "food", "id": 61, "name": "cake"},
        {"supercategory": "furniture", "id": 62, "name": "chair"},
        {"supercategory": "furniture", "id": 63, "name": "couch"},
        {"supercategory": "furniture", "id": 64, "name": "potted plant"},
        {"supercategory": "furniture", "id": 65, "name": "bed"},
        {"supercategory": "furniture", "id": 67, "name": "dining table"},
        {"supercategory": "furniture", "id": 70, "name": "toilet"},
        {"supercategory": "electronic", "id": 72, "name": "tv"},
        {"supercategory": "electronic", "id": 73, "name": "laptop"},
        {"supercategory": "electronic", "id": 74, "name": "mouse"},
        {"supercategory": "electronic", "id": 75, "name": "remote"},
        {"supercategory": "electronic", "id": 76, "name": "keyboard"},
        {"supercategory": "electronic", "id": 77, "name": "cell phone"},
        {"supercategory": "appliance", "id": 78, "name": "microwave"},
        {"supercategory": "appliance", "id": 79, "name": "oven"},
        {"supercategory": "appliance", "id": 80, "name": "toaster"},
        {"supercategory": "appliance", "id": 81, "name": "sink"},
        {"supercategory": "appliance", "id": 82, "name": "refrigerator"},
        {"supercategory": "indoor", "id": 84, "name": "book"},
        {"supercategory": "indoor", "id": 85, "name": "clock"},
        {"supercategory": "indoor", "id": 86, "name": "vase"},
        {"supercategory": "indoor", "id": 87, "name": "scissors"},
        {"supercategory": "indoor", "id": 88, "name": "teddy bear"},
        {"supercategory": "indoor", "id": 89, "name": "hair drier"},
        {"supercategory": "indoor", "id": 90, "name": "toothbrush"}
    ]

    for index_outer, filename in enumerate(os.listdir(folder_path)):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            file_path = os.path.join(folder_path, filename)
            print(f"Processing image: {file_path}")
            with Image.open(file_path) as img:
                width, height = img.size
            factor = (float(width) / 640)**2
            image_id = int(filename.split('.')[0])
            image_file_id = filename.split('.')[0]
            images.append({
                "file_name": filename,
                "height": height,
                "width": width,
                "id": image_id
            })
            folder_pre = os.path.realpath(args.an)
            txt_file_path = os.path.join(f'{folder_pre}', f'{image_file_id}.txt')
            if not os.path.exists(txt_file_path):
                print(f"Warning: Text file {txt_file_path} does not exist.")
                continue
            with open(txt_file_path, 'r') as txt_file:
                lines = txt_file.readlines()
                for index, line in enumerate(lines):
                    # parts = line.strip().split(': ')
                    parts = line.strip().split(' ')
                    if len(parts) == 6:
                        label, bbox_str, scores = float(parts[0]), parts[1:5], float(parts[-1])
                        bbox = np.array([float(x) for x in bbox_str])
                        # scores = bbox[-1]
                        if scores > score_thr:
                            i_str = f"{index:03}"
                            # annotations.append({
                            #     "area": (((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))/factor),
                            #     "iscrowd": 0,
                            #     "image_id": image_id,
                            #     "bbox": [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]],
                            #     "category_id": coco80_to_coco91_class(int(label)),
                            #     "id": int(str(image_id) + i_str),
                            #     "score":scores
                            # })
                            bbox_xywh = xyxy2ltwh(bbox).reshape(1,4) # xyxy2xywh(bbox).reshape(1,4)
                            # bbox_xywh[:, :2] -= bbox_xywh[:, 2:] / 2
                            bbox_xywh = bbox_xywh[0].tolist()
                            annotations.append({
                                "area": (((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))/factor),
                                "iscrowd": 0,
                                "image_id": image_id,
                                "bbox": bbox_xywh,
                                "category_id": coco80_to_coco91_class(int(label)),
                                "id": int(str(image_id) + i_str),
                                "score":scores
                            })
        print("index_outer:", index_outer)

    data = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }


    output_json_path = os.path.realpath(args.outfile)
    if not images or not annotations:
        print("Warning: No images or annotations found. JSON file will not be written.")
    else:
        with open(output_json_path, 'w') as json_file:
            json.dump(annotations, json_file, indent=4)
        print(f"Data successfully written to {output_json_path}")

if __name__ == "__main__":
    main()
