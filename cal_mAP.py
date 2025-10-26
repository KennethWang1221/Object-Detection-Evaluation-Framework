import argparse
import logging
import sys
import io
import os
import json
import pickle
from collections import defaultdict
from contextlib import contextmanager
from contextlib import redirect_stdout
from pycocotools.coco import COCO 
from pycocotools.cocoeval import COCOeval  


@contextmanager
def suppress_stdout_stderr():
    """
    A context manager that redirects stdout and stderr to devnull,
    effectively suppressing all printed output and error messages.
    """
    with open(os.devnull, 'w') as devnull:
        # Save the original file descriptors
        original_stdout_fd = sys.stdout.fileno()
        original_stderr_fd = sys.stderr.fileno()

        # Duplicate the original file descriptors so we can restore them later
        saved_stdout_fd = os.dup(original_stdout_fd)
        saved_stderr_fd = os.dup(original_stderr_fd)

        try:
            # Redirect stdout and stderr to devnull
            os.dup2(devnull.fileno(), original_stdout_fd)
            os.dup2(devnull.fileno(), original_stderr_fd)
            yield
        finally:
            # Restore the original file descriptors
            os.dup2(saved_stdout_fd, original_stdout_fd)
            os.dup2(saved_stderr_fd, original_stderr_fd)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


def main(**args):
    print("Calculating mAP...")
    logging.getLogger().setLevel(logging.ERROR)  # Suppress INFO and WARNING messages globally
    
    coco_annotation = COCO(annotation_file=args['gt_file'])
    # Load Predictions
    coco_val_prediction = coco_annotation.loadRes(args['pred_file'])
    # Perform Evaluation
    coco_eval = COCOeval(coco_annotation, coco_val_prediction, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # Capture evaluation output
    f_stdout = io.StringIO()
    with redirect_stdout(f_stdout):
        coco_eval.summarize()
    
    # Write metrics to file
    metrics_file_path = args['metrics_file']
    metrics_output = f_stdout.getvalue()
    try:
        with open(metrics_file_path, "w") as file:
            if metrics_output.strip():
                file.write(metrics_output)
    except Exception as e:
        logging.error(f"Failed to write metrics to {metrics_file_path}: {e}")
        sys.exit(1)

    print(f"mAP calculation complete! Metrics have been written to {args['metrics_file']}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Calculate mAP between two COCO format JSON files')
    
    parser.add_argument("--gt_file", type=str, required=True,
                        help='Path to ground truth JSON file')
    parser.add_argument("--pred_file", type=str, required=True,
                        help='Path to predictions JSON file')
    parser.add_argument("--metrics_file", type=str, default="metrics.txt",
                        help='Path to save evaluation metrics')
    
    args_par = parser.parse_args()
    main(**vars(args_par))
