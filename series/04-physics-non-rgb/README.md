# 系列图文 04 · 物理光学与非 RGB 感知

[← 上一期：03 · 蒸馏与端侧](../03-distillation-edge/README.md) · [返回主目录](../../README.md) · [第一篇论文实战总指南](../../BEGINNER_RESEARCH_PLAYBOOK.md) · [下一期：05 · 第一视角与具身 →](../05-egocentric-embodied/README.md)

**冻结 RGB 大基座，物理方程来纠偏。**  
本篇是「2027 CV 方向系列」第四期，围绕 **物理光学与非 RGB 感知**，精读 ECCV 2026 Oral & 最佳论文提名 *Poppy*（免训练接入偏振物理约束，法线角误差降低 23%–26%），结合 *Match-Any-Events*（事件相机零样本宽基线匹配 +37.7%）与 *HorizonRelight*（长视频跨帧物理一致重打光），并提供无需购买光学硬件、单卡 3 分钟即可从 0 到 1 跑通的 Jupyter 实战代码与手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.4GB 显存 · 无需光学硬件）

| 文件 | 用途说明 |
| :--- | :--- |
| [`04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](./04_Physics_NonRGB_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：内置斯托克斯–菲涅尔四向偏振前向渲染器与微秒级事件流仿真引擎，带你用冻结 `Depth-Anything-V2-Small` 与 `DINOv2-Small`（0 训练参数）跑通 Mini-Poppy 偏振测试时法线纠偏、高速模糊事件零样本特征匹配、斯托克斯去眩光分解及 300-DPI 论文消融图导出 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、斯托克斯参量与法线指标公式速查卡、没有硬件如何做顶会实验、四行标准消融表与审稿追问防御指南 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透一篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据速查（ECCV 2026 物理与非 RGB 突破）

| 代表工作 | 训练开销与输入模态 | 核心定量收益 |
| :--- | :--- | :--- |
| **Poppy** *(ECCV'26 Oral & Best Paper HM)* | **0 训练参数**（冻结 `Marigold / Lotus-v2 / MoGe-2`）+ 单次 4 角度偏振图 | 横跨 7 个基准将合成集法线平均角误差降低 **23%–26%**，真实强高光/暗黑/无纹理场景降低 **6%–16%** |
| **Match-Any-Events** *(ECCV'26)* | 运动合成引擎 + 多时间尺度稀疏事件 Token 选择 | 高速运动模糊与极端暗光下实现跨数据集零样本宽基线事件匹配，较此前最优事件匹配器提升 **+37.7%** |
| **HorizonRelight** *(ECCV'26)* | 扩散 Transformer 长时序光照建模 | 在长视频重打光中保持跨帧物理光照、材质反射与阴影一致性，消除逐帧闪烁伪影 |

---

## 本期代表论文与开源代码

1. **Poppy: Polarization-Based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation** *(ECCV 2026 Oral & Best Paper HM · Stony Brook University)* — [[arXiv]](https://arxiv.org/abs/2603.27891) · [[Project]](https://irnkim.github.io/poppy/) · [[Code]](https://github.com/irnkim/poppy)
2. **Match-Any-Events: Zero-Shot Motion-Robust Feature Matching Across Wide Baselines for Event Cameras** *(ECCV 2026 · JHU / UPenn)* — [[arXiv]](https://arxiv.org/abs/2604.18744) · [[Code]](https://github.com/spikelab-jhu/Match-Any-Events)
3. **HorizonRelight: Relighting Long-horizon Videos Consistently via Diffusion Transformers** *(ECCV 2026 · NVIDIA)* — [[arXiv]](https://arxiv.org/abs/2606.29095) · [[Project]](https://research.nvidia.com/labs/sil/projects/horizonrelight/)

---

## 一周最小实验、公开测试集与三个起步题

- **免硬件公开真实数据集**：偏振三维法线 `DiLiGenT-Pi / DeepSfP / PISR / NeRSP / SfPUEL`；事件相机 `DSEC / MVSEC / ECD`；红外可见光 `LLVIP / M3FD / FLIR`。
- **一周最小实验**：① 用阿特金森–汉考克菲涅尔方程从法线真值渲染 `0°/45°/90°/135°` 偏振图；② 测冻结 RGB 基座在黑曜石高光曲面上的角误差热力图；③ 运行 70 步免训练斯托克斯–菲涅尔测试时引导观察 `MAE` 骤降；④ 将高速模糊事件流转为多时间尺度指数时间曲面送入冻结 `DINOv2` 对比匹配率。
- **三个单卡起步切口**：① **自适应混合反射偏振/光度测试时物理引导**；② **`<0.5M` 轻量跨模态体素适配器对齐事件/热红外与冻结 `DINOv2/SAM`**；③ **斯托克斯高光–漫反射物理分解赋能水面/玻璃/湿润叶片感知**。
