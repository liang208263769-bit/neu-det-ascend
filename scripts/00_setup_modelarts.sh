#!/usr/bin/env bash
# ==============================================================================
# [环境初始化] 昇腾云 ModelArts (MindSpore 2.7 + Ascend 910B2) 一键复用脚本
#
# 任何成员将本工程上传至新的 ModelArts 实例后，只需运行一次本脚本，即可自动完成：
#   1. 去除 Windows 换行符防止 bash 报错
#   2. 拉取官方 Gitee 源的 MindYOLO 并安装（含 onnxruntime）
#   3. 自动修补 MindYOLO dataset.py 对非纯数字图片名（如 crazing_1.jpg）的兼容问题
# ==============================================================================

set -e

echo "[1/3] 规范脚本换行符..."
sed -i 's/\r$//' scripts/*.sh

echo "[2/3] 拉取并安装 MindYOLO 与 onnxruntime..."
if [ ! -d "mindyolo" ]; then
  GIT_TERMINAL_PROMPT=0 git clone --depth=1 https://gitee.com/mindspore-lab/mindyolo.git
fi
pip install -q -r mindyolo/requirements.txt
pip install -q -e mindyolo --no-deps
pip install -q onnxruntime

echo "[3/3] 自动修补 MindYOLO dataset.py 兼容非纯数字文件名..."
python -c "
p = 'mindyolo/mindyolo/data/dataset.py'
s = open(p, encoding='utf-8').read()
old = 'self.imgIds = [int(Path(im_file).stem) for im_file in self.img_files]'
new = 'self.imgIds = [int(Path(im_file).stem) if Path(im_file).stem.isdigit() else i for i, im_file in enumerate(self.img_files)]'
if old in s:
    open(p, 'w', encoding='utf-8').write(s.replace(old, new, 1))
    print('  -> dataset.py 补丁已应用成功！')
elif new in s:
    print('  -> dataset.py 补丁已存在，无需重复修改。')
else:
    print('  -> [提示] 未匹配到目标行，请人工核对 dataset.py。')
"

echo "============================================================"
echo " ModelArts 环境初始化完成！接下来可直接运行："
echo "   python scripts/01_eda_and_split.py --zip_path ../NEU-DET.zip"
echo "   python scripts/02_preprocess_clahe.py"
echo "   bash scripts/03_train_mindyolo.sh yolov5s_clahe"
echo "============================================================"
