
# src/eval/eval_coco.py
import json
import os
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def evaluate_coco(gt_json, dt_json, iou_type='bbox'):
    '''
    gt_json: path to ground truth COCO json
    dt_json: path to detections json in COCO result format
    '''
    cocoGt = COCO(gt_json)
    cocoDt = cocoGt.loadRes(dt_json)
    cocoEval = COCOeval(cocoGt, cocoDt, iouType=iou_type)
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()
    # returns dictionary of summarized metrics (APs)
    stats = {
        'AP': cocoEval.stats[0],
        'AP50': cocoEval.stats[1],
        'AP75': cocoEval.stats[2],
        'AP_small': cocoEval.stats[3],
        'AP_medium': cocoEval.stats[4],
        'AP_large': cocoEval.stats[5]
    }
    return stats

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', required=True)
    parser.add_argument('--dt', required=True)
    args = parser.parse_args()
    print(evaluate_coco(args.gt, args.dt))
