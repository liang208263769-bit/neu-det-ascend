#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[模块 1] NEU-DET 数据集全量统计、防泄露分层划分与 VOC -> YOLO 格式转换脚本

功能说明：
1. 自动解压 NEU-DET.zip（或直接读取已解压目录）。
2. 解析全部 1,800 个 PASCAL VOC (.xml) 标注文件，统计：
   - 图像级类别分布（每类 300 张）
   - 目标框级类别分布（共 4,189 个框，揭示目标级类别不均衡特性）
   - 目标框相对面积与长宽比统计（支撑报告“为什么选 320x320 及多尺度检测”论证）
3. 严格按主类别进行【分层抽样】（Train 70% / Val 15% / Test 15%，固定随机种子 42），
   确保任意原图只出现在单一子集中，杜绝离线增强导致的数据泄露。
4. 输出标准 YOLO 目录结构（images/、labels/ 及 MindYOLO 所需的 train.txt / val.txt / test.txt）。
"""

import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

# 固定 6 类缺陷名称与 ID 映射（与 configs/neu_det.yaml 保持一致）
CLASSES = [
    "crazing",          # 0: 裂纹
    "inclusion",        # 1: 夹杂
    "patches",          # 2: 斑块
    "pitted_surface",   # 3: 麻面
    "rolled-in_scale",  # 4: 氧化铁皮压入
    "scratches",        # 5: 划痕
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def parse_voc_xml(xml_path: Path):
    """解析单个 VOC XML 文件，返回图像宽高与 YOLO 归一化标注列表"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    img_w = float(size.find("width").text)
    img_h = float(size.find("height").text)

    boxes = []
    for obj in root.findall("object"):
        cls_name = obj.find("name").text.strip()
        if cls_name not in CLASS_TO_ID:
            raise ValueError(f"发现未知类别 '{cls_name}' 于文件 {xml_path}")
        cls_id = CLASS_TO_ID[cls_name]

        bnd = obj.find("bndbox")
        xmin = max(0.0, min(img_w, float(bnd.find("xmin").text)))
        ymin = max(0.0, min(img_h, float(bnd.find("ymin").text)))
        xmax = max(0.0, min(img_w, float(bnd.find("xmax").text)))
        ymax = max(0.0, min(img_h, float(bnd.find("ymax").text)))

        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 0 or bh <= 0:
            continue

        # 转换为 YOLO 归一化中心点与宽高 (xc, yc, w, h)
        xc = (xmin + xmax) / 2.0 / img_w
        yc = (ymin + ymax) / 2.0 / img_h
        nw = bw / img_w
        nh = bh / img_h
        boxes.append((cls_id, cls_name, xc, yc, nw, nh))

    return int(img_w), int(img_h), boxes


def extract_zip_if_needed(zip_path: Path, raw_dir: Path) -> Path:
    """若提供 zip 包则解压至 raw_dir，返回包含 IMAGES 与 ANNOTATIONS 的根目录"""
    if zip_path and zip_path.exists():
        print(f"[信息] 正在解压 {zip_path} -> {raw_dir} ...")
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    # 自动定位包含 IMAGES 和 ANNOTATIONS 的目录
    for candidate in [raw_dir, raw_dir / "NEU-DET"]:
        if (candidate / "IMAGES").is_dir() and (candidate / "ANNOTATIONS").is_dir():
            return candidate
    raise FileNotFoundError(f"在 {raw_dir} 下未找到 IMAGES 与 ANNOTATIONS 目录")


def main():
    parser = argparse.ArgumentParser(description="NEU-DET 数据统计与防泄露分层划分")
    parser.add_argument("--zip_path", type=str, default="../NEU-DET.zip", help="NEU-DET.zip 压缩包路径")
    parser.add_argument("--raw_dir", type=str, default="data/raw", help="解压后的原始数据目录")
    parser.add_argument("--out_dir", type=str, default="data/neu_det_yolo", help="输出的 YOLO 格式数据目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（保证划分可复现）")
    parser.add_argument("--train_ratio", type=float, default=0.70, help="训练集比例")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="验证集比例")
    args = parser.parse_args()

    random.seed(args.seed)
    src_root = extract_zip_if_needed(Path(args.zip_path), Path(args.raw_dir))
    img_dir = src_root / "IMAGES"
    ann_dir = src_root / "ANNOTATIONS"
    out_dir = Path(args.out_dir)

    # 1. 全量扫描与统计
    samples_by_primary_cls = defaultdict(list)
    box_cls_counter = Counter()
    img_cls_counter = Counter()
    boxes_per_img = []
    box_area_ratios = defaultdict(list)

    xml_files = sorted(ann_dir.glob("*.xml"))
    print(f"[信息] 共发现 XML 标注文件: {len(xml_files)} 个")

    for xml_path in xml_files:
        stem = xml_path.stem
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"缺少对应图像文件: {img_path}")

        w, h, boxes = parse_voc_xml(xml_path)
        if not boxes:
            continue

        # 按文件名前缀（主类别）进行分层抽样，保证 6 类在 train/val/test 严格均衡
        primary_cls = boxes[0][1]
        samples_by_primary_cls[primary_cls].append((img_path, boxes))
        img_cls_counter[primary_cls] += 1
        boxes_per_img.append(len(boxes))

        for _, cname, _, _, nw, nh in boxes:
            box_cls_counter[cname] += 1
            box_area_ratios[cname].append(nw * nh)

    # 2. 分层划分（Train 70% / Val 15% / Test 15%）
    splits = {"train": [], "val": [], "test": []}
    for cls_name in CLASSES:
        items = samples_by_primary_cls[cls_name]
        random.shuffle(items)
        n = len(items)
        n_train = int(round(n * args.train_ratio))
        n_val = int(round(n * args.val_ratio))
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    # 3. 写入 YOLO 目录结构与索引文件
    for split_name, items in splits.items():
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        list_lines = []

        for img_path, boxes in items:
            dst_img = out_dir / "images" / split_name / img_path.name
            dst_lbl = out_dir / "labels" / split_name / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dst_img)

            with open(dst_lbl, "w", encoding="utf-8") as f:
                for cls_id, _, xc, yc, nw, nh in boxes:
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

            # MindYOLO 相对于 train.txt 所在目录解析路径
            list_lines.append(f"./images/{split_name}/{img_path.name}\n")

        with open(out_dir / f"{split_name}.txt", "w", encoding="utf-8") as f:
            f.writelines(sorted(list_lines))

    # 4. 保存统计报告 JSON（可直接用于课程报告画图与制表）
    summary = {
        "total_images": sum(img_cls_counter.values()),
        "total_boxes": sum(box_cls_counter.values()),
        "avg_boxes_per_image": round(sum(boxes_per_img) / len(boxes_per_img), 3),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "image_counts_by_class": dict(img_cls_counter),
        "box_counts_by_class": dict(box_cls_counter),
        "avg_box_area_ratio_by_class": {
            k: round(sum(v) / len(v), 4) for k, v in box_area_ratios.items()
        },
        "seed": args.seed,
    }
    summary_path = out_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n================ NEU-DET 数据集统计与划分完成 ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[信息] 统计摘要已保存至: {summary_path}")


if __name__ == "__main__":
    main()
