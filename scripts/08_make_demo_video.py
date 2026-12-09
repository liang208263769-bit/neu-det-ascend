#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[模块 7-可视化] Atlas 200I DK A2 端侧实时推理与双屏工业质检演示视频生成脚本

功能说明：
在 200I DK A2 上加载 .om 模型逐帧推理测试集带钢图像，生成高清晰度双屏对照演示视频：
  - 左屏：原始待检带钢表面图像
  - 右屏：Ascend 310B4 NPU 实时推理画框结果（类别 + 置信度）
  - 顶部 HUD：平台、模型名、帧号/样本名、纯 NPU 单帧时延(ms)、实时 FPS、检出缺陷数
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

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
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color), r, (left, top)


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
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thr)[0] + 1]
    return keep


def postprocess(output, orig_shape, ratio, pad, conf_thr=0.15, iou_thr=0.45):
    preds = output[0] if output.ndim == 3 else output
    obj_conf, cls_scores = preds[:, 4], preds[:, 5:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = obj_conf * cls_scores[np.arange(len(preds)), cls_ids]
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
    res = []
    for c in np.unique(cls_ids):
        idx = np.where(cls_ids == c)[0]
        for k in nms(boxes[idx], scores[idx], iou_thr):
            res.append((int(c), float(scores[idx[k]]), boxes[idx[k]].tolist()))
    return res


def main():
    ap = argparse.ArgumentParser(description="Atlas 200I DK A2 双屏质检演示视频生成")
    ap.add_argument("--om_path", required=True, help=".om 模型路径")
    ap.add_argument("--img_dir", required=True, help="测试图像目录")
    ap.add_argument("--out_video", default="demo_200i.mp4", help="输出视频文件路径")
    ap.add_argument("--model_tag", default="YOLOv5s-CLAHE-FP16", help="HUD 显示的模型标签")
    ap.add_argument("--img_size", type=int, default=320)
    ap.add_argument("--conf_thr", type=float, default=0.15)
    ap.add_argument("--fps", type=float, default=5.0, help="演示视频播放帧率（默认 5 FPS 便于看清每帧）")
    args = ap.parse_args()

    from ais_bench.infer.interface import InferSession
    session = InferSession(0, args.om_path)

    imgs = sorted(Path(args.img_dir).glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"未在 {args.img_dir} 找到 .jpg 图片")

    # 预热 5 次，消除冷启动时延抖动
    dummy = np.zeros((1, 3, args.img_size, args.img_size), dtype=np.float32)
    for _ in range(5):
        session.infer([dummy])

    panel = 480
    hud_h = 64
    gap = 8
    total_w = panel * 2 + gap
    total_h = panel + hud_h

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out_video, fourcc, args.fps, (total_w, total_h))

    for idx, p in enumerate(imgs):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        pad_im, r, pad = letterbox(im, args.img_size)
        blob = np.ascontiguousarray(
            np.transpose(cv2.cvtColor(pad_im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        )

        t0 = time.perf_counter()
        out = session.infer([blob])[0]
        npu_ms = (time.perf_counter() - t0) * 1000.0
        npu_fps = 1000.0 / max(npu_ms, 0.01)

        dets = postprocess(out, (h, w), r, pad, args.conf_thr, 0.45)

        left = cv2.resize(im, (panel, panel), interpolation=cv2.INTER_CUBIC)
        right = left.copy()
        sx, sy = panel / w, panel / h
        for c, s, (x1, y1, x2, y2) in dets:
            bx1, by1, bx2, by2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
            cv2.rectangle(right, (bx1, by1), (bx2, by2), COLORS[c], 2)
            cv2.putText(right, f"{CLASSES[c]} {s:.2f}", (bx1, max(18, by1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[c], 2, cv2.LINE_AA)

        # 左右屏底部标签条
        cv2.rectangle(left, (0, panel - 28), (panel, panel), (25, 25, 25), -1)
        cv2.putText(left, "Input Strip Surface (CLAHE)", (10, panel - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(right, (0, panel - 28), (panel, panel), (25, 25, 25), -1)
        cv2.putText(right, f"Ascend 310B4 Detection (conf>={args.conf_thr})", (10, panel - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)

        body = np.hstack([left, np.full((panel, gap, 3), 40, dtype=np.uint8), right])

        hud = np.full((hud_h, total_w, 3), 24, dtype=np.uint8)
        line1 = f"Atlas 200I DK A2 (310B4) | Model: {args.model_tag} | Frame: {idx+1}/{len(imgs)} ({p.name})"
        line2 = f"NPU Latency: {npu_ms:.2f} ms ({npu_fps:.1f} FPS) | Defects Detected: {len(dets)}"
        cv2.putText(hud, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(hud, line2, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 180), 2, cv2.LINE_AA)

        writer.write(np.vstack([hud, body]))

    writer.release()
    print(f"[完成] 双屏产线质检演示视频已生成: {args.out_video} (共 {len(imgs)} 帧)")


if __name__ == "__main__":
    main()
