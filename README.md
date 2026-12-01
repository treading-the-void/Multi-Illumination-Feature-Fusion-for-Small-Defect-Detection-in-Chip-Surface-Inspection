# Multi-Illumination Feature Fusion for Small Defect Detection in Chip Surface Inspection

芯片表面具有反光和纹理复杂的特点，划伤、崩角、色差和颗粒等缺陷在不同光照条件下的表现差异明显；单一光照难以同时突出所有缺陷。本工作采集同一芯片在四种光照条件下的配准图像，利用不同光照提供的互补信息进行缺陷检测。

我们以 D-FINE 为检测框架，通过共享主干提取四视图特征，在 P3–P5 多尺度特征上使用空间门控学习不同位置的光照权重，再通过有界残差将跨光照信息融入基础融合特征，最终输出一套芯片级缺陷检测结果。

本仓库提供最终模型的推理和芯片级多标签评估代码、模型权重，以及一组芯片的四张光照图片示例。

## 项目架构

```text
项目根目录/
├── README.md                         项目说明与使用方法
├── README_zh.md                      中文使用说明
├── README_en.md                      英文说明
├── LICENSE                           D-FINE 上游 Apache-2.0 许可证
├── requirements.txt                  Python 依赖
├── .gitattributes                    模型权重 Git LFS 跟踪规则
├── .gitignore                        数据、输出和缓存忽略规则
├── infer.py                          四光照图像推理入口
├── train.py                          D-FINE 训练与检测评估入口
│
├── configs/dfine/custom/
│   └── proposed.yml                  最终空间门控模型的独立配置
│
├── src/
│   ├── core/                         配置读取与模块注册
│   ├── data/
│   │   ├── dataset/                  四视图及 COCO 数据集
│   │   │   └── chip_multiview_dataset.py
│   │   └── transforms/               图像和标注变换
│   ├── nn/backbone/
│   │   ├── hgnetv2.py                HGNetv2 主干
│   │   └── multiview_hgnetv2.py      四视图共享主干与空间门控融合
│   ├── zoo/dfine/
│   │   ├── dfine_multiview.py        多视图检测器封装
│   │   ├── hybrid_encoder.py         多尺度特征编码
│   │   ├── dfine_decoder.py          D-FINE 检测解码
│   │   ├── dfine_criterion.py        检测损失
│   │   └── postprocessor.py          检测后处理
│   ├── solver/                       训练与验证流程
│   ├── optim/                        优化器及学习率相关组件
│   └── misc/                         分布式、日志和框操作等工具
│
├── tools/
│   ├── eval_chip_multilabel.py        芯片级多标签分类评估
│   ├── paired_inference.py            配对四视图批量推理
│   ├── prepare_chip_multiview.py      四视图标注合并工具
│   └── visualize_four_views.py        四光照预测可视化
│
├── examples/chip_0369/
│   ├── L0.bmp ~ L3.bmp               第 369 组芯片的四光照图片
│   ├── predictions.json              示例预测框和类别分数
│   └── prediction_preview.jpg        四视图预测预览图
├── docs/example_multiview.json       虚构的标注格式示例
├── tests/smoke_example.py            示例推理及可视化检查
└── weights/
    ├── proposed_best.pth             最终空间门控模型参数
    └── README.md                     权重来源和哈希说明
```


## 环境准备

已验证的环境为 Linux、Python 3.10.16、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128 和 NVIDIA GPU。创建环境并安装相互匹配的 PyTorch 和 torchvision 后，执行：

```bash
pip install -r requirements.txt
```

尚未完成全新环境的依赖安装验证。以下命令均从本项目根目录运行。若需 CPU 推理，可将 `--device cuda` 改为 `--device cpu`。

## 第 369 组芯片推理

四张输入必须是同一芯片、尺寸一致且空间对齐的图片，按 L0、L1、L2、L3 顺序输入：

```bash
python infer.py --checkpoint weights/proposed_best.pth \
  --views examples/chip_0369/L0.bmp examples/chip_0369/L1.bmp \
          examples/chip_0369/L2.bmp examples/chip_0369/L3.bmp \
  --device cuda --output output_369.json

python tools/visualize_four_views.py \
  --views examples/chip_0369/L0.bmp examples/chip_0369/L1.bmp \
          examples/chip_0369/L2.bmp examples/chip_0369/L3.bmp \
  --predictions output_369.json --output output_369.jpg
```


推理输出包括原图像素坐标的 `xyxy` 框、预测分数和类别 ID。类别依次为：0 划伤/擦伤、1 崩角/缺口、2 色差、3 颗粒/异物。

## 芯片级多标签分类评估

该统计需要准备完整四视图验证集及合并后的芯片级 COCO 标注，默认目录结构为：

```text
datasets/
├── chip_view0/images/val/
├── chip_view1/images/val/
├── chip_view2/images/val/
├── chip_view3/images/val/
└── chip_multiview/instances_val_multiview.json
```

每个 COCO 图像记录应包含 `id`、`file_name`、`view_file_names`（L0–L3 的四个文件名）、`width`、`height` 和 `chip_group_id`。标注为每颗芯片一套合并后的缺陷框，类别 ID 为 0–3。`docs/example_multiview.json` 是虚构格式示例。若数据位置不同，可修改 `configs/dfine/custom/proposed.yml` 中验证集相关路径。

```bash
python tools/eval_chip_multilabel.py \
  --checkpoint weights/proposed_best.pth
```

默认分类置信度阈值为 `0.55`。同一芯片某类存在至少一个达到阈值的预测框，即判定该类缺陷存在。结果和预测缓存写入 `output/`。

## 模型权重说明

权重约 125 MiB，超过 GitHub 普通单文件 100 MiB 限制；目录已提供 Git LFS 规则。


