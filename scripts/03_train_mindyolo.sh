#!/usr/bin/env bash
# ==============================================================================
# [模块 3 / 4] ModelArts 昇腾 910B2 (MindSpore 2.7 + MindYOLO 0.5.0) 一键训练脚本
#
# 支持 4 组完整实验（通过第一个参数指定）：
#   1. yolov5n_raw   : 基线模型 (YOLOv5n, 320x320, 原始图像, 100 epochs)
#   2. yolov5n_clahe : 预处理消融 (YOLOv5n, 320x320, CLAHE 增强, 150 epochs)
#   3. yolov5s_raw   : 模型规模对照 (YOLOv5s, 320x320, 原始图像, 150 epochs)
#   4. yolov5s_clahe : 最终推荐模型 (YOLOv5s, 320x320, CLAHE 增强, 150 epochs)
#
# 注意：ModelArts 数据盘仅 5 GiB，脚本已限制 keep_checkpoint_max=2 防止磁盘写满。
# ==============================================================================

set -e

EXP_NAME=${1:-"yolov5s_clahe"}
MINDYOLO_DIR=${MINDYOLO_DIR:-"./mindyolo"}
IMG_SIZE=320
BATCH_SIZE=32

case "$EXP_NAME" in
  yolov5n_raw)
    CFG="./configs/yolov5n_neu.yaml"
    EPOCHS=100
    ;;
  yolov5n_clahe)
    CFG="./configs/yolov5n_neu_clahe.yaml"
    EPOCHS=150
    ;;
  yolov5s_raw)
    CFG="./configs/yolov5s_neu.yaml"
    EPOCHS=150
    ;;
  yolov5s_clahe)
    CFG="./configs/yolov5s_neu_clahe.yaml"
    EPOCHS=150
    ;;
  *)
    echo "用法: bash scripts/03_train_mindyolo.sh [yolov5n_raw | yolov5n_clahe | yolov5s_raw | yolov5s_clahe]"
    exit 1
    ;;
esac

SAVE_DIR="./outputs/${EXP_NAME}"
mkdir -p "${SAVE_DIR}"

echo "============================================================"
echo " 启动实验: ${EXP_NAME}"
echo " 合并配置: ${CFG}"
echo " 输入尺寸: ${IMG_SIZE}x${IMG_SIZE} | Epochs: ${EPOCHS} | Batch: ${BATCH_SIZE}"
echo " 输出目录: ${SAVE_DIR}"
echo "============================================================"

python "${MINDYOLO_DIR}/train.py" \
  --config "${CFG}" \
  --device_target Ascend \
  --img_size "${IMG_SIZE}" \
  --epochs "${EPOCHS}" \
  --per_batch_size "${BATCH_SIZE}" \
  --save_dir "${SAVE_DIR}" \
  --keep_checkpoint_max 2 \
  --run_eval False

echo "[完成] 实验 ${EXP_NAME} 训练结束，权重保存在 ${SAVE_DIR}/"
