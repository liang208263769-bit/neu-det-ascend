#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[模块 2] CLAHE 对比度受限自适应直方图均衡化（输入预处理消融实验）

工程动机：
热轧带钢表面受产线光照不均影响，裂纹（crazing）和氧化铁皮压入（rolled-in_scale）
常呈现极低对比度，导致模型漏检（FN）。本脚本严格复用模块 1 划分好的 train/val/test
目录与标签，仅对图像执行 CLAHE 局部对比度增强，确保消融实验满足单一变量原则。
"""

import argparse
import shutil
from pathlib import Path

import cv2


def apply_clahe(img_path: Path, dst_path: Path, clip_limit: float, tile_size: int):
    """读取灰度图并应用 CLAHE 对比度增强后保存"""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法读取图像: {img_path}")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    enhanced = clahe.apply(img)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), enhanced)


def main():
    parser = argparse.ArgumentParser(description="生成 CLAHE 预处理消融数据集")
    parser.add_argument("--src_dir", type=str, default="data/neu_det_yolo", help="原始划分后的 YOLO 目录")
    parser.add_argument("--dst_dir", type=str, default="data/neu_det_yolo_clahe", help="CLAHE 增强输出目录")
    parser.add_argument("--clip_limit", type=float, default=2.0, help="CLAHE 对比度裁剪阈值")
    parser.add_argument("--tile_size", type=int, default=8, help="CLAHE 局部网格大小")
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)

    if not src_dir.exists():
        raise FileNotFoundError(f"请先运行 01_eda_and_split.py 生成 {src_dir}")

    # 1. 复制标签目录（标签框坐标与原图完全一致）
    for split in ["train", "val", "test"]:
        src_lbl_dir = src_dir / "labels" / split
        dst_lbl_dir = dst_dir / "labels" / split
        if dst_lbl_dir.exists():
            shutil.rmtree(dst_lbl_dir)
        shutil.copytree(src_lbl_dir, dst_lbl_dir)

        # 2. 对图像执行 CLAHE 并重新生成 MindYOLO 路径索引
        src_img_dir = src_dir / "images" / split
        dst_img_dir = dst_dir / "images" / split
        list_lines = []
        img_files = sorted(src_img_dir.glob("*.jpg"))
        for img_path in img_files:
            dst_img = dst_img_dir / img_path.name
            apply_clahe(img_path, dst_img, args.clip_limit, args.tile_size)
            list_lines.append(f"./images/{split}/{img_path.name}\n")

        with open(dst_dir / f"{split}.txt", "w", encoding="utf-8") as f:
            f.writelines(list_lines)
        print(f"[信息] {split} 集 CLAHE 处理完成: {len(img_files)} 张")

    print(f"[完成] CLAHE 消融数据集已生成至: {dst_dir}")


if __name__ == "__main__":
    main()
