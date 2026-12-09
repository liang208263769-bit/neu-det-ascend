#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[模块 6-1] MindSpore (MindYOLO) 模型导出为静态 Shape ONNX / MindIR 脚本

说明：
Atlas 200I DK A2 端侧部署推荐使用固定输入尺寸 (1, 3, 320, 320) 的静态 ONNX 模型，
再经 CANN ATC 工具转换为 .om 离线模型（或导出 MindIR 供 MindSpore Lite 转换）。
"""

import argparse
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="将 MindYOLO 权重导出为 ONNX 与 MindIR")
    parser.add_argument("--mindyolo_dir", type=str, default="./mindyolo", help="MindYOLO 源码目录")
    parser.add_argument("--config", type=str, required=True, help="模型 yaml 配置路径")
    parser.add_argument("--weight", type=str, required=True, help="训练好的 .ckpt 权重路径")
    parser.add_argument("--img_size", type=int, default=320, help="静态导出输入分辨率（默认 320）")
    parser.add_argument("--out_dir", type=str, default="./outputs/export", help="导出文件保存目录")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_script = Path(args.mindyolo_dir) / "deploy" / "export.py"

    if not deploy_script.exists():
        raise FileNotFoundError(f"未找到 MindYOLO 导出脚本: {deploy_script}")

    for fmt in ["ONNX", "MINDIR"]:
        cmd = [
            "python",
            str(deploy_script),
            "--config", args.config,
            "--weight", args.weight,
            "--per_batch_size", "1",
            "--file_format", fmt,
            "--device_target", "Ascend",
            "--img_size", str(args.img_size),
        ]
        print(f"[信息] 正在导出 {fmt} 格式: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    # 汇总当前工作目录下刚生成的导出文件体积
    print("\n================ 模型导出体积核查 ================")
    for ext in ["*.onnx", "*.mindir"]:
        for p in sorted(Path(".").glob(ext)):
            size_mb = p.stat().st_size / (1024 * 1024)
            target = out_dir / p.name
            p.replace(target)
            print(f"已归档: {target} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
