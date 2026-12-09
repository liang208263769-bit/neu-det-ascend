# 面向智能制造产线的带钢表面缺陷轻量化检测与端侧量化部署

本项目为机器学习课程设计完整交付工程，围绕 **NEU-DET** 热轧带钢表面缺陷真实工业数据集，完成了 **“数据全量统计与防泄露分层划分 → CLAHE 对比度增强消融 → 昇腾云 ModelArts (MindSpore 2.7 + Ascend 910B2) 训练与模型规模对比 → 工程安全阈值寻优 → CANN ATC 转换 FP16/FP32 OM → Atlas 200I DK A2 (7046 节点) 端侧实测与双屏演示视频生成”** 的完整闭环。

## 1. 核心实测成果一览
- **最优端侧模型**：`YOLOv5s-CLAHE-FP16`（`320×320` 输入，`conf_thr=0.15`，`.om` 体积 `16.0 MB`）
- **精度提升**：相比初期 `YOLOv5n` 原图基线，宏平均召回率从 **`52.86%`** 提升至 **`72.92%`**，裂纹（`crazing`）召回率提升 **13 倍**（`3.03% → 39.39%`），测试集总漏检目标从 `276` 降至 **`159`**（下降 `42.4%`）。
- **Atlas 200I DK A2 实机性能**（270 张测试集预热后实测）：
  - `YOLOv5n-FP16`（5.2 MB）：纯 NPU **`10.805 ms` (`92.55 FPS`)**，端到端 `18.940 ms` (`52.80 FPS`)
  - `YOLOv5s-FP16`（16.0 MB）：纯 NPU **`12.630 ms` (`79.18 FPS`)**，端到端 `20.871 ms` (`47.91 FPS`)，较 FP32 提速 **13.5%**

## 2. Atlas 200I DK A2 端侧实机检测前后对比展示（5 组典型缺陷）

以下 5 组样本均由 **Atlas 200I DK A2 (`Ascend 310B4`)** 加载 `yolov5s_320_clahe_fp16.om` 实机推理生成，每组横向展示 **检测前表面图像（左）** 与 **端侧实时检测结果（右）**：

| 缺陷类别 | 检测前（待检带钢表面） | 检测后（200I DK A2 实机推理画框） |
| :---: | :---: | :---: |
| **裂纹 (`crazing`)** | <img src="results/showcase/crazing_before.jpg" width="220" alt="crazing before" /> | <img src="results/showcase/crazing_after.jpg" width="220" alt="crazing after" /> |
| **夹杂 (`inclusion`)** | <img src="results/showcase/inclusion_before.jpg" width="220" alt="inclusion before" /> | <img src="results/showcase/inclusion_after.jpg" width="220" alt="inclusion after" /> |
| **斑块 (`patches`)** | <img src="results/showcase/patches_before.jpg" width="220" alt="patches before" /> | <img src="results/showcase/patches_after.jpg" width="220" alt="patches after" /> |
| **麻面 (`pitted_surface`)** | <img src="results/showcase/pitted_surface_before.jpg" width="220" alt="pitted surface before" /> | <img src="results/showcase/pitted_surface_after.jpg" width="220" alt="pitted surface after" /> |
| **划痕 (`scratches`)** | <img src="results/showcase/scratches_before.jpg" width="220" alt="scratches before" /> | <img src="results/showcase/scratches_after.jpg" width="220" alt="scratches after" /> |

## 3. 完整工程目录结构
```text
neu-det-ascend/
├── README.md                                  # 项目总览、核心成果与操作手册
├── .gitignore                                 # 忽略大权重与原始数据缓存
├── configs/
│   ├── neu_det.yaml                           # 原始 6 类缺陷数据集配置
│   ├── neu_det_clahe.yaml                     # CLAHE 消融数据集配置
│   ├── yolov5n_neu.yaml                       # YOLOv5n 原图合并配置
│   ├── yolov5n_neu_clahe.yaml                 # YOLOv5n CLAHE 合并配置
│   ├── yolov5s_neu.yaml                       # YOLOv5s 原图合并配置
│   └── yolov5s_neu_clahe.yaml                 # YOLOv5s CLAHE 合并配置
├── scripts/
│   ├── 01_eda_and_split.py                    # [成员1] XML 统计、防泄露 7:1.5:1.5 分层划分与 VOC->YOLO
│   ├── 02_preprocess_clahe.py                 # [成员2] CLAHE 对比度增强消融数据集生成
│   ├── 03_train_mindyolo.sh                   # [成员3/4] ModelArts 昇腾 910B2 训练脚本
│   ├── 04_eval_onnx_test.py                   # [成员5] ONNX 测试集推理与后处理验证
│   ├── 04_eval_error_analysis.py              # [成员5] Precision/Recall/F1/F2、混淆矩阵与漏检分析
│   ├── 05_export_onnx_mindir.py               # [成员6] MindSpore 导出静态 ONNX / MindIR
│   ├── 06_convert_om.sh                       # [成员6] CANN ATC 转 Ascend310B4 FP16/FP32 .om
│   ├── 07_infer_200i.py                       # [成员7] Atlas 200I DK A2 实机推理与单帧时延测速
│   └── 08_make_demo_video.py                  # [成员7] 200I DK A2 双屏质检演示视频 (demo_200i.mp4) 生成
└── docs/
    ├── 01_选题与数据来源说明.md                # 选题确认材料
    ├── 02_8人分工与答辩速记卡.md               # 8 人分工表 + 每人答辩高频追问参考答案
    ├── 03_AI使用声明模板.md                    # 已填实的 AI 参与步骤与人工核查清单
    └── 04_课程报告核心底稿与完整实验数据汇总.md # 完整理论论证、消融总表与板端性能分析底稿
```

## 4. 最终交付物核对清单（对照课设评分项）
- [x] **代码与 Git 记录（10%）**：本目录全套 9 个脚本 + 6 个配置文件，建议各组员按 `docs/02_8人分工与答辩速记卡.md` 认领对应脚本，分批用各自账号提交 Git。
- [x] **板端部署与演示视频（25%）**：从 7046 开发板下载 `demo_200i.mp4`（270 帧双屏实时画框与 HUD），并可附加一段 30 秒电脑录屏（展示在 7046 执行 `npu-smi info` 与 `07_infer_200i.py` 打印实时 FPS 的终端过程）。
- [x] **课程报告（40%）**：直接基于 `docs/04_课程报告核心底稿与完整实验数据汇总.md` 排版成 Word/PDF，插入从 `cloud_results.zip` 解压出的混淆矩阵图与画框对比图，附 `docs/03_AI使用声明模板.md`。
- [x] **期末答辩（25%）**：将 `docs/02_8人分工与答辩速记卡.md` 与 `docs/04_课程报告核心底稿与完整实验数据汇总.md` 发给组员制作 PPT 并熟悉各自负责模块的答辩问答。
