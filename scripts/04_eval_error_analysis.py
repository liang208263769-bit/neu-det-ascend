#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[模块 5] 目标检测评估指标（Precision / Recall / F1 / F2）、混淆矩阵与漏检工程分析脚本

工程意义：
工业质检中，漏检（False Negative）会导致不合格钢材流入下游工序，代价远高于误检（FP）。
因此本脚本除计算常规 Precision / Recall / F1 外，额外计算 F2-Score（召回率权重为精确率 2 倍），
并自动导出：
  1. 各类别详细指标汇总表（metrics_by_class.csv）
  2. 目标级混淆矩阵热力图（confusion_matrix.png，直观暴露“裂纹 vs 氧化铁皮”等易混类）
  3. 漏检样本清单（missed_samples.json，用于课程报告错例分析）
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def xywh_to_xyxy(box):
    """YOLO 归一化 (xc, yc, w, h) -> (x1, y1, x2, y2)"""
    xc, yc, w, h = box
    return [xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0]


def compute_iou(b1, b2):
    """计算两个归一化框的交并比 IoU"""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def load_yolo_txt(txt_path: Path, is_pred: bool = False):
    """读取 YOLO 标签或预测文件，返回 [(cls_id, [x1,y1,x2,y2], conf), ...]"""
    items = []
    if not txt_path.exists():
        return items
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            box = xywh_to_xyxy([float(x) for x in parts[1:5]])
            conf = float(parts[5]) if is_pred and len(parts) >= 6 else 1.0
            items.append((cls_id, box, conf))
    return items


def save_confusion_matrix_png(cm: np.ndarray, out_path: Path):
    """绘制并保存混淆矩阵热力图（行=真实类别，列=预测类别，最后一列/行为背景漏检与误检）"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] 未安装 matplotlib，跳过热力图绘制，仅保存数值矩阵。")
        return

    labels = CLASSES + ["background"]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title("NEU-DET Detection Confusion Matrix (IoU >= 0.5)")

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > cm.max() * 0.5 else "black", fontsize=9)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="目标检测评估与漏检工程分析")
    parser.add_argument("--gt_dir", type=str, default="data/neu_det_yolo/labels/test", help="测试集真实标签目录")
    parser.add_argument("--pred_dir", type=str, required=True, help="预测结果 txt 目录 (每行: cls xc yc w h conf)")
    parser.add_argument("--out_dir", type=str, default="outputs/eval_analysis", help="分析结果输出目录")
    parser.add_argument("--iou_thr", type=float, default=0.5, help="匹配 IoU 阈值")
    parser.add_argument("--conf_thr", type=float, default=0.25, help="置信度阈值")
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nc = len(CLASSES)
    # 混淆矩阵维度 (nc+1) x (nc+1)，索引 nc 代表 background（漏检或误检）
    cm = np.zeros((nc + 1, nc + 1), dtype=int)
    tp = np.zeros(nc, dtype=int)
    fp = np.zeros(nc, dtype=int)
    fn = np.zeros(nc, dtype=int)
    missed_samples = []

    gt_files = sorted(gt_dir.glob("*.txt"))
    for gt_file in gt_files:
        gts = load_yolo_txt(gt_file, is_pred=False)
        preds = [p for p in load_yolo_txt(pred_dir / gt_file.name, is_pred=True) if p[2] >= args.conf_thr]
        preds.sort(key=lambda x: x[2], reverse=True)

        matched_gt = set()
        for p_cls, p_box, _ in preds:
            best_iou, best_idx = 0.0, -1
            for idx, (g_cls, g_box, _) in enumerate(gts):
                if idx in matched_gt:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou, best_idx = iou, idx

            if best_iou >= args.iou_thr and best_idx >= 0:
                matched_gt.add(best_idx)
                g_cls = gts[best_idx][0]
                cm[g_cls, p_cls] += 1
                if g_cls == p_cls:
                    tp[g_cls] += 1
                else:
                    fp[p_cls] += 1
                    fn[g_cls] += 1
            else:
                cm[nc, p_cls] += 1  # 背景误检为缺陷
                fp[p_cls] += 1

        for idx, (g_cls, _, _) in enumerate(gts):
            if idx not in matched_gt:
                cm[g_cls, nc] += 1  # 真实缺陷被漏检
                fn[g_cls] += 1
                missed_samples.append({"image": gt_file.stem + ".jpg", "missed_class": CLASSES[g_cls]})

    # 汇总并保存 CSV
    csv_path = out_dir / "metrics_by_class.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "TP", "FP", "FN(Missed)", "Precision", "Recall", "F1", "F2(Safety)"])
        for i, cname in enumerate(CLASSES):
            p = tp[i] / (tp[i] + fp[i]) if (tp[i] + fp[i]) > 0 else 0.0
            r = tp[i] / (tp[i] + fn[i]) if (tp[i] + fn[i]) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            f2 = 5 * p * r / (4 * p + r) if (4 * p + r) > 0 else 0.0
            writer.writerow([cname, tp[i], fp[i], fn[i], f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", f"{f2:.4f}"])

    save_confusion_matrix_png(cm, out_dir / "confusion_matrix.png")
    with open(out_dir / "missed_samples.json", "w", encoding="utf-8") as f:
        json.dump(missed_samples, f, indent=2, ensure_ascii=False)

    print(f"[完成] 类别指标表已保存: {csv_path}")
    print(f"[完成] 混淆矩阵图已保存: {out_dir / 'confusion_matrix.png'}")
    print(f"[完成] 共记录漏检目标 {len(missed_samples)} 个，详见: {out_dir / 'missed_samples.json'}")


if __name__ == "__main__":
    main()
