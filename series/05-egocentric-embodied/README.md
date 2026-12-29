# 系列图文 05 · 第一视角与轻量具身

[返回主目录](../../README.md)

**从看懂第一视角，到毫秒级闭环动手。**  
本篇是「2027 CV 方向系列」第五期，围绕 **第一视角视觉与轻量具身智能**，精读 CVPR 2026 的 *EgoEdit*（100k 第一视角手物交互视频对与单卡实时流式推理）与 *VIRAL*（大规模纯视觉 Sim-to-Real 全身操作迁移），结合 *NitroGen*（CVPR 2026 提名 · 开源通用交互视觉–动作基座）与 *XR-Poser*（AR/VR 窄视野重度自遮挡全身姿态估计），并提供零真机、零 MuJoCo/C++ 编译踩坑即可在单卡 3 分钟跑完的从 0 到 1 Jupyter 实战代码与手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.3GB 显存 · 无需真机械臂或 C++ 编译）

| 文件 | 用途说明 |
| :--- | :--- |
| [`05_Egocentric_Embodied_ZeroToOne_Lab.ipynb`](./05_Egocentric_Embodied_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：纯 Python 内置第一视角手物交互与闭环桌面抓取环境，基于冻结 `DINOv2-Small` 跑通流式头动补偿抗遮挡功能区（Affordance）追踪、VLA 交互 Token 剪枝（256→32）+ 4 步动作分块高频加速、以及 `VIRAL` 风格纯视觉 Sim-to-Real 零样本鲁棒迁移 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、没有真机械臂如何做顶会具身课题、四大核心概念白话拆解、三条独立论文深化路线与常见报错急救表 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透两篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据与代表论文

1. **EgoEdit: Dataset, Real-Time Streaming Model, and Benchmark for Egocentric Video Editing** *(CVPR 2026 · Snap Research)*  
   构建包含 **100k** 第一视角手物交互编辑视频对的 `EgoEditData`（显式保护前景双手几何与交互遮挡边界）及评测剧烈自我运动（Egomotion）下时序稳定性的 `EgoEditBench`，并提出可在**单张 GPU** 上实时运行的流式自回归架构。  
   [[arXiv]](https://arxiv.org/abs/2512.06065) · [[Code]](https://github.com/snap-research/EgoEdit)

2. **VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation** *(CVPR 2026 · NVIDIA)*  
   在仿真环境中通过大规模视觉域随机化与感知对齐直接学习基于视觉输入的全身移动操作策略，无需脆弱的真机奖励工程即可零样本稳健迁移到真实场景。  
   [[arXiv]](https://arxiv.org/abs/2511.15200) · [[Project]](https://viral-humanoid.github.io/) · [[Code]](https://github.com/NVlabs/GR00T-VisualSim2Real)

3. **NitroGen: An Open Foundation Model for Generalist Gaming Agents** *(CVPR 2026 Honorable Mention · NVIDIA / Stanford / Caltech)*  
   面向多样化交互视觉环境的开源通用视觉–动作基础模型，验证大规模交互视频与动作预训练对跨环境实时闭环控制的泛化能力。  
   [[arXiv]](https://arxiv.org/abs/2601.02427) · [[Project]](https://nitrogen.minedojo.org/) · [[Code]](https://github.com/MineDojo/NitroGen)

4. **XR-Poser: Accurate Egocentric Human Motion Estimation for AR/VR** *(CVPR 2026)*  
   针对 AR/VR 头显窄身体视野（Limited Body FoV）与重度自遮挡设计的 Transformer 人体运动估计框架，支持对无标注第一视角数据集自动打标。  
   [[Project & Publications]](https://filipmrc.github.io/publications/)
