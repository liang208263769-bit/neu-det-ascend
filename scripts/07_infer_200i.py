#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[模块 7] Atlas 200I DK A2 端侧 OM 模型推理、NMS 画框与单帧时延测速脚本

依赖环境（200I DK A2 常见预装）：
  - ais_bench (华为昇腾官方 Python 推理工具包: pip install aclruntime / ais_bench)
  - opencv-python, numpy

输出产出：
  1. 带检测框、类别名称与置信度的可视化图像（用于答辩演示视频与报告配图）
  2. YOLO 格式预测 .txt 文件（可直接输入 04_eval_error_analysis.py 计算板端真实精度）
  3. 端侧性能报告 latency_report.json（平均单帧 NPU 推理时延 ms、端到端时延 ms、FPS）
"""

import argparse
import json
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

# 为 6 类缺陷分配高对比度可视化边框颜色 (BGR)
COLORS = [
    (0, 0, 255),     # crazing - 红
    (0, 165, 255),   # inclusion - 橙
    (0, 255, 255),   # patches - 黄
    (0, 255, 0),     # pitted_surface - 绿
    (255, 144, 30),  # rolled-in_scale - 蓝
    (255, 0, 255),   # scratches - 紫
]


def letterbox(img, new_shape=320, color=(114, 114, 114)):
    """等比例缩放并灰边填充至 320x320，避免拉伸造成细长划痕/裂纹失真"""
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
    """纯 NumPy 实现非极大值抑制（NMS），零额外框架依赖"""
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
    """解码 YOLOv5 输出张量 [1, N, 5+nc] 并还原至原图坐标"""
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

    # (xc, yc, w, h) -> (x1, y1, x2, y2) 并映射回原图尺度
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
    parser = argparse.ArgumentParser(description="Atlas 200I DK A2 端侧推理与测速")
    parser.add_argument("--om_path", type=str, required=True, help=".om 模型路径")
    parser.add_argument("--img_dir", type=str, required=True, help="待推理测试图像目录")
    parser.add_argument("--out_dir", type=str, default="outputs/board_infer", help="可视化与预测结果输出目录")
    parser.add_argument("--img_size", type=int, default=320, help="模型输入尺寸")
    parser.add_argument("--conf_thr", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou_thr", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--device_id", type=int, default=0, help="NPU 设备号（200I DK A2 默认为 0）")
    args = parser.parse_args()

    # 延迟导入 ais_bench，方便非板端环境做语法检查
    from ais_bench.infer.interface import InferSession

    session = InferSession(args.device_id, args.om_path)
    img_files = sorted(Path(args.img_dir).glob("*.jpg"))
    if not img_files:
        raise FileNotFoundError(f"在 {args.img_dir} 中未找到 .jpg 图像")

    out_dir = Path(args.out_dir)
    vis_dir = out_dir / "vis"
    txt_dir = out_dir / "pred_txt"
    vis_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    # 预热 5 次，排除首次加载 NPU 上下文的冷启动抖动
    dummy = np.zeros((1, 3, args.img_size, args.img_size), dtype=np.float32)
    for _ in range(5):
        session.infer([dummy])

    npu_times_ms = []
    e2e_times_ms = []

    for img_path in img_files:
        t0 = time.perf_counter()
        img_bgr = cv2.imread(str(img_path))
        h, w = img_bgr.shape[:2]

        # 预处理：Letterbox + BGR2RGB + 归一化 + HWC2CHW
        padded, ratio, pad = letterbox(img_bgr, args.img_size)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None, ...])

        # 纯 NPU 推理计时
        t_npu0 = time.perf_counter()
        outputs = session.infer([blob])
        t_npu1 = time.perf_counter()

        dets = postprocess(outputs[0], (h, w), ratio, pad, args.conf_thr, args.iou_thr)
        t1 = time.perf_counter()

        npu_times_ms.append((t_npu1 - t_npu0) * 1000.0)
        e2e_times_ms.append((t1 - t0) * 1000.0)

        # 保存 YOLO 格式预测结果与画框可视化图
        with open(txt_dir / f"{img_path.stem}.txt", "w", encoding="utf-8") as f:
            for cls_id, conf, (x1, y1, x2, y2) in dets:
                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {conf:.4f}\n")

                color = COLORS[cls_id % len(COLORS)]
                cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"{CLASSES[cls_id]} {conf:.2f}"
                cv2.putText(img_bgr, label, (int(x1), max(12, int(y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        cv2.imwrite(str(vis_dir / img_path.name), img_bgr)

    avg_npu = float(np.mean(npu_times_ms))
    avg_e2e = float(np.mean(e2e_times_ms))
    report = {
        "om_model": str(args.om_path),
        "num_images": len(img_files),
        "avg_npu_latency_ms": round(avg_npu, 3),
        "avg_e2e_latency_ms": round(avg_e2e, 3),
        "npu_fps": round(1000.0 / avg_npu, 2),
        "e2e_fps": round(1000.0 / avg_e2e, 2),
    }
    with open(out_dir / "latency_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ Atlas 200I DK A2 端侧推理性能报告 ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
