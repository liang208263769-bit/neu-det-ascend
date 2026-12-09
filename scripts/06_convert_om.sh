#!/usr/bin/env bash
# ==============================================================================
# [模块 6-2] CANN ATC 模型转换脚本（ONNX -> Atlas 200I DK A2 .om 模型）
#
# 功能：
#   自动转换 FP16（端侧默认加速精度）与 FP32（高精度对照）两个版本的 .om 模型，
#   方便在课程报告中展开“精度—体积—单帧推理时延”对比分析。
#
# 说明：
#   Atlas 200I DK A2 芯片型号通常为 Ascend310B4（拿到板子后可用 npu-smi info 核对）。
#   本脚本既可在 ModelArts (CANN 8.2) 中提前转换，也可直接在开发板端运行。
# ==============================================================================

set -e

ONNX_PATH=${1:-"outputs/export/yolov5n.onnx"}
OUT_PREFIX=${2:-"outputs/om/yolov5n_320"}
SOC_VERSION=${SOC_VERSION:-"Ascend310B4"}
INPUT_SHAPE=${INPUT_SHAPE:-"x:1,3,320,320"}

mkdir -p "$(dirname "${OUT_PREFIX}")"

echo "============================================================"
echo " 源 ONNX 模型 : ${ONNX_PATH}"
echo " 目标芯片型号 : ${SOC_VERSION}"
echo " 静态输入形状 : ${INPUT_SHAPE}"
echo "============================================================"

# 1. 转换 FP16 端侧优化模型（强制全部算子优先 FP16，速度最快、体积最小）
echo "[1/2] 正在转换 FP16 OM 模型..."
atc \
  --model="${ONNX_PATH}" \
  --framework=5 \
  --output="${OUT_PREFIX}_fp16" \
  --soc_version="${SOC_VERSION}" \
  --input_format=NCHW \
  --input_shape="${INPUT_SHAPE}" \
  --precision_mode=force_fp16

# 2. 转换 FP32 对照模型（用于精度—时延量化消融对比）
echo "[2/2] 正在转换 FP32 OM 模型..."
atc \
  --model="${ONNX_PATH}" \
  --framework=5 \
  --output="${OUT_PREFIX}_fp32" \
  --soc_version="${SOC_VERSION}" \
  --input_format=NCHW \
  --input_shape="${INPUT_SHAPE}" \
  --precision_mode=force_fp32

echo "\n================ OM 模型体积对比 ================"
ls -lh "${OUT_PREFIX}_fp16.om" "${OUT_PREFIX}_fp32.om"
