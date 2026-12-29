# 系列图文 03 · 能力蒸馏与端侧小模型

[← 上一期：02 · 3D/4D 重建](../02-3d-4d-geometry/README.md) · [返回主目录](../../README.md) · [第一篇论文实战总指南](../../BEGINNER_RESEARCH_PLAYBOOK.md) · [下一期：04 · 物理光学与非 RGB →](../04-physics-non-rgb/README.md)

**大模型的能力，几兆小网络来跑。**  
本篇是「2027 CV 方向系列」第三期，围绕 **能力蒸馏与端侧小模型**，精读 CVPR 2026 的 *DrivePI*（0.5B 反超 7B）与 *GenieDrive*（3.47M 参数、41 FPS），结合 *Fast-ThinkAct*（延迟 −89.3%）与 *ChordEdit*（一步低能量传输），并提供新手从 0 到 1 Jupyter 蒸馏与加速实战代码。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.6GB 显存 · 3 分钟跑完）

| 文件 | 用途说明 |
| :--- | :--- |
| [`03_Distillation_Edge_ZeroToOne_Lab.ipynb`](./03_Distillation_Edge_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：涵盖冻结 `DINOv2-Base`（86.6M）向 `0.28M`（~1.13MB）深度可分离端侧小网络的特征+软标签混合蒸馏、免训练中间层 CLS 注意力动态视觉 Token 剪枝与可视化、16 步向 1 步隐空间传输压缩、帕累托前沿图绘制与 TorchScript 纯 CPU 部署实测 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、混合蒸馏 $T^2$ 梯度配平公式与剪枝算力核算、四行标准消融表模板及审稿高频追问防御指南 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透两篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据速查（为什么“借大训小”性价比最高）

| 代表工作 | 参数 / 体积压缩比 | 精度与速度关键收益 |
| :--- | :--- | :--- |
| **DrivePI** *(CVPR'26)* | **0.5B** vs **7B**（参数量仅 1/14） | nuScenes-QA **+2.5%** 反超 `OpenDriveVLA-7B`；碰撞率 **−70%**（`0.37% → 0.11%`）；3D 占用 **+10.3 RayIoU**；规划 L2 误差 **−32%**（`0.72m → 0.49m`） |
| **GenieDrive** *(CVPR'26)* | 仅 **3.47M 参数**，三平面体积仅前人 **58%** | 达到 **41 FPS** 实时推理；4D 占用预测 mIoU **+7.2%**；生成视频 FVD 降低 **20.7%** |
| **Fast-ThinkAct** *(CVPR'26)* | 冗长文字思维链 → 紧凑隐空间规划向量 | 推理延迟最高砍掉 **89.3%**，同时完整保持长程操作与失败恢复能力 |
| **ChordEdit** *(CVPR'26 Best Student HM)* | 多步扩散编辑 → **1 步**低能量传输 | 免训练、免反演动态最优传输控制，大幅消除多步采样计算开销 |

---

## 本期代表论文与开源代码

1. **DrivePI: Spatial-aware 4D MLLM for Unified Autonomous Driving Understanding, Perception, Prediction and Planning** *(CVPR 2026)* — [[arXiv]](https://arxiv.org/abs/2512.12799) · [[Code]](https://github.com/happinesslz/DrivePI)
2. **GenieDrive: Towards Physics-Aware Driving World Model with 4D Occupancy Guided Video Generation** *(CVPR 2026)* — [[arXiv]](https://arxiv.org/abs/2512.12751) · [[Code]](https://github.com/Huster-YZY/GenieDrive)
3. **Fast-ThinkAct: Efficient Vision-Language-Action Reasoning via Verbalizable Latent Planning** *(CVPR 2026)* — [[arXiv]](https://arxiv.org/abs/2601.09708) · [[Project]](https://jasper0314-huang.github.io/fast-thinkact/)
4. **ChordEdit: One-Step Low-Energy Transport for Image Editing** *(CVPR 2026 Best Student Paper HM · GDUT / PKU)* — [[arXiv]](https://arxiv.org/abs/2602.19083) · [[Project]](https://chordedit.github.io/) · [[Code]](https://github.com/ChordEdit/ChordEdit)

---

## 一周最小实验、公开测试集与三个起步题

- **常用轻量公开基准**：细粒度分类 `Beans / PlantVillage / CUB-200 / CIFAR-100`；密集分割与工业质检 `Cityscapes / ADE20K / MVTec-AD`。
- **一周最小实验**：① 测清冻结 `DINOv2-Base`（86.6M）精度上限与延迟；② 对比 `0.28M` 端侧网络从头硬训 vs 特征+软标签混合蒸馏；③ 实测免训练剪除 65% 背景 Token 的提速比；④ 绘出 `FPS – Accuracy – Params` 帕累托气泡图并导出 TorchScript 测纯 CPU 帧率。
- **三个单卡起步切口**：① **面向密集检测/分割的局部关系亲和度蒸馏**；② **图像复杂度自适应的预算感知 Token 合并**；③ **多步慢推理向单步隐空间规划压缩**。
