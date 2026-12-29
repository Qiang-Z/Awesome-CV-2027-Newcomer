# 系列图文 03 · 能力蒸馏与端侧小模型

[返回主目录](../../README.md)

**大模型的能力，几兆小网络来跑。**  
本篇是「2027 CV 方向系列」第三期，围绕 **能力蒸馏与端侧小模型**，精读 CVPR 2026 的 *DrivePI*（0.5B 反超 7B）与 *GenieDrive*（3.47M 参数、41 FPS），结合 *Fast-ThinkAct*（延迟 −89.3%）与 *ChordEdit*（一步低能量传输），并提供新手从 0 到 1 Jupyter 蒸馏与加速实战代码。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.6GB 显存 · 3 分钟跑完）

| 文件 | 用途说明 |
| :--- | :--- |
| [`03_Distillation_Edge_ZeroToOne_Lab.ipynb`](./03_Distillation_Edge_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：涵盖冻结 `DINOv2-Base`（86.6M）向 `<0.5M` 深度可分离端侧小网络的特征+软标签蒸馏、免训练中间层动态视觉 Token 剪枝、16 步向 1 步隐空间传输压缩、帕累托前沿图绘制与 TorchScript 纯 CPU 部署实测 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、蒸馏与剪枝核心机制拆解、三条独立论文深化路线与常见报错急救表 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透两篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据与代表论文

1. **DrivePI: Spatial-aware 4D MLLM for Unified Autonomous Driving Understanding, Perception, Prediction and Planning** *(CVPR 2026)*  
   仅用 **0.5B** `Qwen2.5` 基座融合 4D 空间占用与流信息，在 nuScenes-QA 上以 **+2.5%** 反超 `OpenDriveVLA-7B`，碰撞率比 ORION 降低 **70%**（`0.37% → 0.11%`），3D 占用超 FB-OCC **+10.3 RayIoU**，规划 L2 误差比 VAD 降低 **32%**（`0.72m → 0.49m`）。  
   [[arXiv]](https://arxiv.org/abs/2512.12799) · [[Code]](https://github.com/happinesslz/DrivePI)

2. **GenieDrive: Towards Physics-Aware Driving World Model with 4D Occupancy Guided Video Generation** *(CVPR 2026)*  
   将高分辨率 4D 占用压缩进体积仅为前人 **58%** 的隐三平面表示，仅用 **3.47M** 参数即实现 **41 FPS** 实时推理，预测 mIoU 提升 **+7.2%**，视频生成 FVD 降低 **20.7%**。  
   [[arXiv]](https://arxiv.org/abs/2512.12751) · [[Code]](https://github.com/Huster-YZY/GenieDrive)

3. **Fast-ThinkAct: Efficient Vision-Language-Action Reasoning via Verbalizable Latent Planning** *(CVPR 2026)*  
   将教师模型的冗长显式思维链蒸馏为紧凑隐空间规划表示，在保持长程操作与失败恢复能力的同时，推理延迟最高降低 **89.3%**。  
   [[arXiv]](https://arxiv.org/abs/2601.09708) · [[Project]](https://jasper0314-huang.github.io/fast-thinkact/)

4. **ChordEdit: One-Step Low-Energy Transport for Image Editing** *(CVPR 2026 Best Student Paper HM · GDUT / PKU)*  
   免训练、免反演的动态最优传输低能量一步图像编辑控制策略。  
   [[arXiv]](https://arxiv.org/abs/2602.19083) · [[Project]](https://chordedit.github.io/) · [[Code]](https://github.com/ChordEdit/ChordEdit)
