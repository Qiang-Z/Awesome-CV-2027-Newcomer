# 系列图文 04 · 物理光学与非 RGB 感知

[返回主目录](../../README.md)

**冻结 RGB 大基座，物理方程来纠偏。**  
本篇是「2027 CV 方向系列」第四期，围绕 **物理光学与非 RGB 感知**，精读 ECCV 2026 Oral & 最佳论文提名 *Poppy*（免训练接入偏振物理约束，法线角误差降低 23%–26%），结合 *Match-Any-Events*（事件相机零样本宽基线匹配 +37.7%）与 *HorizonRelight*（长视频跨帧物理一致重打光），并提供无需购买光学硬件、单卡 3 分钟即可从 0 到 1 跑通的 Jupyter 实战代码与手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.4GB 显存 · 无需光学硬件）

| 文件 | 用途说明 |
| :--- | :--- |
| [`04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](./04_Physics_NonRGB_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：内置斯托克斯–菲涅尔四向偏振前向渲染器与微秒级事件流仿真引擎，带你用冻结 `Depth-Anything-V2-Small` 与 `DINOv2-Small`（0 训练参数）跑通 Mini-Poppy 偏振测试时法线纠偏、高速模糊事件零样本特征匹配、斯托克斯去眩光分解及 300-DPI 论文消融图导出 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、斯托克斯偏振与事件时间曲面白话拆解、没有硬件如何做顶会实验、三条独立论文深化路线与常见报错急救表 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透一篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据与代表论文

1. **Poppy: Polarization-Based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation** *(ECCV 2026 Oral & Best Paper Honorable Mention · Stony Brook University)*  
   全程冻结预训练 RGB 法线基座（扩散、流匹配与前馈网络 `Marigold / Lotus-v2 / MoGe-2` 均即插即用），仅用单次拍摄的 4 角度偏振图（$0^\circ, 45^\circ, 90^\circ, 135^\circ$）在测试时施加斯托克斯–菲涅尔可微渲染一致性引导；横跨 7 个基准将合成集平均角误差降低 **23%–26%**，真实场景降低 **6%–16%**，并支持漫反射与镜面辐射分量物理分解。  
   [[arXiv]](https://arxiv.org/abs/2603.27891) · [[Project]](https://irnkim.github.io/poppy/) · [[Code]](https://github.com/irnkim/poppy)

2. **Match-Any-Events: Zero-Shot Motion-Robust Feature Matching Across Wide Baselines for Event Cameras** *(ECCV 2026 · JHU / UPenn)*  
   结合运动合成框架、多时间尺度注意力与稀疏感知事件 Token 选择机制，在高速运动模糊与极端暗光下实现跨数据集零样本宽基线事件匹配，较此前最优事件特征匹配器提升 **+37.7%**。  
   [[arXiv]](https://arxiv.org/abs/2604.18744) · [[Code]](https://github.com/spikelab-jhu/Match-Any-Events)

3. **HorizonRelight: Relighting Long-horizon Videos Consistently via Diffusion Transformers** *(ECCV 2026 · NVIDIA)*  
   利用扩散 Transformer 在长时序视频中维持跨帧物理光照、材质反射与阴影几何的一致性，消除传统逐帧重打光的闪烁伪影。  
   [[arXiv]](https://arxiv.org/abs/2606.29095) · [[Project]](https://research.nvidia.com/labs/sil/projects/horizonrelight/)
