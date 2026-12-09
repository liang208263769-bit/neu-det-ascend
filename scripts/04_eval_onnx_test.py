#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[模块 5-前置] 云端 ONNX 模型测试集推理与后处理验证脚本

作用：
1. 在 ModelArts 云端使用与 200I DK A2 完全一致的 Letterbox + NMS 后处理逻辑，
   对导出的静态 ONNX 模型进行全量测试集（270 张）推理。
2. 生成 YOLO 格式预测 txt（无缝对接 04_eval_error_analysis.py 输出混淆矩阵与 F2-Score）
   以及带框可视化图片（提前验证模型精度与后处理正确性）。
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
COLORS = [
    (0, 0, 255),
    (0, 165, 255),
    (0, 255, 255),
    (0, 255, 0),
    (255, 144, 30),
    (255, 0, 255),
]


def letterbox(img, new_shape=320, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape - new_w) / 2, (new_shape - new_h) / 2
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top)


def nms(boxes, scores, iou_thr=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thr)[0] + 1]
    return keep


def postprocess(output, orig_shape, ratio, pad, conf_thr=0.25, iou_thr=0.45):
    preds = output[0] if output.ndim == 3 else output
    obj_conf = preds[:, 4]
    cls_scores = preds[:, 5:]
    cls_ids = np.argmax(cls_scores, axis=1)
    cls_conf = cls_scores[np.arange(len(preds)), cls_ids]
    scores = obj_conf * cls_conf

    mask = scores >= conf_thr
    preds, scores, cls_ids = preds[mask], scores[mask], cls_ids[mask]
    if len(preds) == 0:
        return []

    boxes = np.zeros_like(preds[:, :4])
    boxes[:, 0] = (preds[:, 0] - preds[:, 2] / 2 - pad[0]) / ratio
    boxes[:, 1] = (preds[:, 1] - preds[:, 3] / 2 - pad[1]) / ratio
    boxes[:, 2] = (preds[:, 0] + preds[:, 2] / 2 - pad[0]) / ratio
    boxes[:, 3] = (preds[:, 1] + preds[:, 3] / 2 - pad[1]) / ratio

    h, w = orig_shape
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

    results = []
    for c in np.unique(cls_ids):
        idx = np.where(cls_ids == c)[0]
        keep = nms(boxes[idx], scores[idx], iou_thr)
        for k in keep:
            results.append((int(c), float(scores[idx[k]]), boxes[idx[k]].tolist()))
    return results


def main():
    parser = argparse.ArgumentParser(description="ONNX 测试集推理与后处理验证")
    parser.add_argument("--onnx_path", type=str, required=True, help="导出的 .onnx 模型路径")
    parser.add_argument("--img_dir", type=str, default="data/neu_det_yolo/images/test", help="测试集图像目录")
    parser.add_argument("--out_dir", type=str, default="outputs/eval_yolov5n_raw", help="预测与可视化输出目录")
    parser.add_argument("--img_size", type=int, default=320, help="输入尺寸")
    parser.add_argument("--conf_thr", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou_thr", type=float, default=0.45, help="NMS IoU 阈值")
    args = parser.parse_args()

    sess = ort.InferenceSession(args.onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    print(f"[信息] ONNX 加载成功，输入节点名: {input_name}, 形状: {sess.get_inputs()[0].shape}")

    out_dir = Path(args.out_dir)
    txt_dir = out_dir / "pred_txt"
    vis_dir = out_dir / "vis"
    txt_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(Path(args.img_dir).glob("*.jpg"))
    for idx, img_path in enumerate(img_files):
        img_bgr = cv2.imread(str(img_path))
        h, w = img_bgr.shape[:2]
        padded, ratio, pad = letterbox(img_bgr, args.img_size)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None, ...])

        out = sess.run(None, {input_name: blob})[0]
        if idx == 0:
            print(f"[信息] ONNX 输出张量形状: {out.shape}")
        dets = postprocess(out, (h, w), ratio, pad, args.conf_thr, args.iou_thr)

        with open(txt_dir / f"{img_path.stem}.txt", "w", encoding="utf-8") as f:
            for cls_id, conf, (x1, y1, x2, y2) in dets:
                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {conf:.4f}\n")
                if idx < 30:  # 保存前 30 张带框图用于人工抽检与报告配图
                    color = COLORS[cls_id % len(COLORS)]
                    cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(img_bgr, f"{CLASSES[cls_id]} {conf:.2f}",
                                (int(x1), max(12, int(y1) - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        if idx < 30:
            cv2.imwrite(str(vis_dir / img_path.name), img_bgr)

    print(f"[完成] 全部 {len(img_files)} 张测试图推理完成，预测结果保存至: {txt_dir}")


if __name__ == "__main__":
    main()
