# 大模型之后，视觉还能做什么 (Awesome-CV-2027-Newcomer)

**中文** | [English](./README_EN.md)

给 2027 年计算机视觉（CV）科研新人的选题思考、26 篇顶会代表论文导读与单卡普通人切入指南。

本仓库整理自实验室一线选题笔记，聚焦于**算力有限（1–2 张消费级 GPU）的普通课题组如何避开千卡底座内卷，在大模型时代找到能跑通、能发顶会/顶刊的真实切口**。仓库内所有论文、项目页与开源代码链接均已逐一联网核验，并配套了全部 6 个方向免申请权重即可跑通的 **7 步从 0 到 1 Jupyter 实验代码与实战手册**。

> **新手起步必读**：[**《第一篇视觉论文实战指南 (BEGINNER_RESEARCH_PLAYBOOK.md)》**](./BEGINNER_RESEARCH_PLAYBOOK.md) —— 含 **3 分钟按硬件/背景选方向决策表**、**六大方向公开标准数据集与核心指标全景表**、**顶会/一区 SCI 四张标准实验表设计模板** 及 **投稿前 8 条防拒稿硬伤自检清单**。

---

## 目录

- [写在前面：看论文之前的四个选题判断](#写在前面看论文之前的四个选题判断)
- [2026 顶会获奖论文墙与读奖思考](#2026-顶会获奖论文墙与读奖思考)
- [六大可切入方向与代表论文](#六大可切入方向与代表论文)
  - [01 · VLM 盲区与测试时增强](#01--vlm-盲区与测试时增强)
  - [02 · 3D/4D 重建与几何表示](#02--3d4d-重建与几何表示)
  - [03 · 能力蒸馏与端侧小模型](#03--能力蒸馏与端侧小模型)
  - [04 · 物理光学与非 RGB 感知](#04--物理光学与非-rgb-感知)
  - [05 · 第一视角与轻量具身](#05--第一视角与轻量具身)
  - [06 · AI4Science 与专业场景视觉](#06--ai4science-与专业场景视觉)
- [半年推进节奏与投稿时间窗](#半年推进节奏与投稿时间窗)
- [系列图文与从 0 到 1 Jupyter 实战代码（全 6 期）](#系列图文与从-0-到-1-jupyter-实战代码全-6-期)
- [配套 6 页导读海报与高清 PDF](#配套-6-页导读海报与高清-pdf)

---

## 写在前面：看论文之前的四个选题判断

1. **UNSOLVED · 大模型接管的是“网页图文常识”，不是视觉的全部**  
   多模态底座在看图说话上很强，但一遇到三维动态几何、非 RGB 物理成像、毫秒级端侧闭环和专业场景跨域退化，依然到处是盲区。
2. **READING · 大厂发论文是在修底座，我们看论文是去找它的短板**  
   别顺着大厂叙事去羡慕千卡集群。读顶会时重点翻实验最后两页的失败案例和局限性，它公开承认做不好的地方，往往就是你的起步题目。
3. **ENTRY · 算力有限时，优先选“免训练校准、蒸馏、物理先验”**  
   一两张消费级卡别碰重训底座和自建大集。冻结现成开源模型，在推理期纠偏、往几兆小网络里蒸馏、或引入光学几何方程，投入产出比最高。
4. **TASTE · 把一个真问题测透，胜过在老榜单上硬凑三个新模块**  
   在饱和通用集上叠注意力涨零点几个点越来越难发。先用干净实验把一个具体失效原因讲透，再给出一招极简解法，反而最容易打动审稿人。

---

## 2026 顶会获奖论文墙与读奖思考

| # | 论文 | 会议与奖项 | 机构 | 方向 | 链接 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 01 | **Efficiently Reconstructing Dynamic Scenes One D4RT at a Time** | CVPR'26 Best Paper | Google DeepMind / UCL / Oxford | 4D 动态重建 | [arXiv](https://arxiv.org/abs/2512.08924) · [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_Efficiently_Reconstructing_Dynamic_Scenes_One_D4RT_at_a_Time_CVPR_2026_paper.html) · [Project](https://d4rt-paper.github.io/) |
| 02 | **Native and Compact Structured Latents for 3D Generation (O-Voxel)** | CVPR'26 Best Student Paper | Tsinghua / MSR / USTC | 3D 生成表示 | [arXiv](https://arxiv.org/abs/2512.14692) · [Code (TRELLIS.2)](https://github.com/microsoft/TRELLIS.2) |
| 03 | **SAM 3D: 3Dfy Anything in Images** | CVPR'26 Honorable Mention | Meta | 单图到 3D | [arXiv](https://arxiv.org/abs/2511.16624) · [Code](https://github.com/facebookresearch/sam-3d-objects) |
| 04 | **NitroGen: An Open Foundation Model for Generalist Gaming Agents** | CVPR'26 Honorable Mention | NVIDIA / Stanford / Caltech | 通用智能体 | [arXiv](https://arxiv.org/abs/2601.02427) · [Project](https://nitrogen.minedojo.org/) · [Code](https://github.com/MineDojo/NitroGen) |
| 05 | **ChordEdit: One-Step Low-Energy Transport for Image Editing** | CVPR'26 Best Student HM | GDUT / PKU | 一步图像编辑 | [arXiv](https://arxiv.org/abs/2602.19083) · [Project](https://chordedit.github.io/) · [Code](https://github.com/ChordEdit/ChordEdit) |
| 06 | **Heat Kernel Textures — the Geodesic Gaussians That Do Not Splat** | ECCV'26 Best Paper | Imperial College London | 几何纹理表示 | [arXiv](https://arxiv.org/abs/2609.07557) · [Project](https://circle-group.github.io/research/HeatKernelTextures/) · [Code](https://github.com/circle-group/hktex) |
| 07 | **Poppy: Polarization-based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation** | ECCV'26 Honorable Mention | Stony Brook | 偏振 · 免训练 | [arXiv](https://arxiv.org/abs/2603.27891) · [Project](https://irnkim.github.io/poppy/) · [Code](https://github.com/irnkim/poppy) |
| 08 | **MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting** | NeurIPS'26 Best Paper (E&D) | MIT et al. | 野生动物运动基准 | [arXiv](https://arxiv.org/abs/2609.15780) · [Code](https://github.com/justinkay/movebench) |

> **读奖思考**  
> 别被大厂名单吓住，这 8 篇其实分成了两条完全不同的路：`D4RT`、`SAM 3D`、`NitroGen` 是大厂重算力修底座，普通人拿来当工具即可，别去硬仿；更该学的是 `Poppy`（免训练把偏振物理约束接入现成模型）、`Heat Kernel Textures`（单张消费级卡改进底层几何数学）和 `ChordEdit`（给现成大模型减步提速）——踩在开源底座上加一个物理或数学巧劲，单卡照样冲大奖。

---

## 六大可切入方向与代表论文

### 01 · VLM 盲区与测试时增强
*模型会看，但常常看错*

- **开源起步**：[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [InternVL3.5](https://github.com/OpenGVLab/InternVL) · [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) · [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)
- **代表论文**：
  - **Vision Language Models are Biased** *(ICLR 2026)* — 揭示 5 个前沿 VLM 在反事实图像计数上准确率从 `100%` 暴跌至 `17.05%`（`75.70%` 错答精确落在常识记忆值），证明语言先验严重压制真实视觉证据。 [[arXiv]](https://arxiv.org/abs/2505.23941) [[Project]](https://vlmsarebiased.github.io/) [[Code]](https://github.com/anvo25/vlms-are-biased)
  - **Improving Vision-language Models with Perception-centric Process Reward Models (Perceval)** *(CVPR 2026)* — 抽取图像相关原子声明并做 token 级视觉感知核查与截断重生成，克服传统多数投票同质化盲猜。 [[arXiv]](https://arxiv.org/abs/2604.24583) [[Code]](https://github.com/RUCAIBox/Perceval)
  - **Monet: Reasoning in Latent Visual Space Beyond Images and Language** *(CVPR 2026)* — 在连续隐视觉空间中进行推理，突破纯文字思维链的感知信息丢失瓶颈。 [[arXiv]](https://arxiv.org/abs/2511.21395) [[Code]](https://github.com/NOVAglow646/Monet)
- **常用公开测试集与必测指标**：`VLMBias` (`anvo25/vlms-are-biased`)、`MMVP`、`HallusionBench`、`POPE`、`CountBench`；必报 **`Accuracy (%) ↑`**、**`Bias Rate (%) ↓`**（背答案率）与 **`Latency (ms/img) ↓`**。
- **普通人怎么做**：这几篇说明 VLM 常靠语言常识“猜图”，纠偏比扩参更有效。别碰预训练，直接冻结 2B–8B 开源模型，针对计数、遮挡或方位错觉做免训练空间裁剪、动态对比解码或声明级核查，单卡就能跑通。
- **从 0 到 1 实战入口**：[专题首页与 4 页海报](./series/01-vlm-blind-spots/) · [`01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`](./series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb)（[Colab 一键运行](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb)）· [保姆级手册](./series/01-vlm-blind-spots/TUTORIAL_0_TO_1.md)

---

### 02 · 3D/4D 重建与几何表示
*从像素到可交互的世界*

- **开源起步**：[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [VGGT](https://github.com/facebookresearch/vggt) · [DUSt3R](https://github.com/naver/dust3r) · [gsplat](https://github.com/nerfstudio-project/gsplat) · [TRELLIS.2](https://github.com/microsoft/TRELLIS.2)
- **代表论文**（另见上方获奖墙 `D4RT`、`O-Voxel`、`SAM 3D`、`Heat Kernel Textures`）：
  - **ZipMap: Linear-Time Stateful 3D Reconstruction via Test-Time Training** *(CVPR 2026)* — 用测试时训练（TTT）快速权重将长序列多视角压缩进固定大小场景隐状态，不到 10 秒重建 700+ 帧（比 $O(N^2)$ 全局注意力快 20 倍以上）。 [[arXiv]](https://arxiv.org/abs/2603.04385) [[Project]](https://haian-jin.github.io/ZipMap/) [[Code]](https://github.com/haian-jin/ZipMap)
  - **LSRM: High-Fidelity Object-Centric Reconstruction via Scaled Context Windows** *(ECCV 2026 HM · Meta)* — 扩展上下文窗口的高保真物体级稀疏重建。 [[arXiv]](https://arxiv.org/abs/2604.05182) [[Project]](https://lzqsd.github.io/LSRM.github.io/) [[Code]](https://github.com/facebookresearch/Large-Sparse-Reconstruction-Model)
  - **FunRec: Reconstructing Functional 3D Scenes from Egocentric Interaction Videos** *(CVPR 2026)* — 从日常第一视角人手交互视频中自动分割可动部件、反演铰链运动学参数并导出仿真兼容的 URDF/USD 模型。 [[arXiv]](https://arxiv.org/abs/2604.05621) [[Project]](https://functionalscenes.github.io/)
- **常用公开测试集与必测指标**：`NYUv2`、`ETH3D`、`7-Scenes`、`DTU`、`PartNet-Mobility` / `OPDMulti`；必报深度 **`AbsRel ↓ / RMSE (m) ↓ / δ < 1.25 (%) ↑`**、点云 **`Chamfer Distance ↓ / F-Score ↑`**、关节 **`Axis Err (°) ↓`** 与 **`FPS ↑`**。
- **普通人怎么做**：风向已从静态慢优化转向流式提速（`ZipMap`）与可动部件恢复（`FunRec`）。别训通用 4D 大底座，拿现成几何基座专攻高反光/弱纹理材质修复、日常视频关节数字孪生，或单卡改进底层流形几何表征。
- **从 0 到 1 实战入口**：[专题首页与 4 页海报](./series/02-3d-4d-geometry/) · [`02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](./series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb)（[Colab 一键运行](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb)）· [保姆级手册](./series/02-3d-4d-geometry/TUTORIAL_0_TO_1.md)

---

### 03 · 能力蒸馏与端侧小模型
*大模型的能力，小模型来跑*

- **开源起步**：[DINOv2](https://github.com/facebookresearch/dinov2) · [DINOv3](https://github.com/facebookresearch/dinov3) · [SAM 3](https://github.com/facebookresearch/sam3) · [Wan2.2](https://github.com/Wan-Video/Wan2.2) · [FLUX](https://github.com/black-forest-labs/flux)
- **代表论文**（另见上方获奖墙 `ChordEdit`）：
  - **DrivePI: Spatial-aware 4D MLLM for Unified Autonomous Driving Understanding, Perception, Prediction and Planning** *(CVPR 2026)* — 仅用 `0.5B` 基座融合 4D 空间几何监督即在 nuScenes-QA 上以 `+2.5%` 反超 `7B` 通用模型，碰撞率降低 `70%`，规划误差降低 `32%`。 [[arXiv]](https://arxiv.org/abs/2512.12799) [[Code]](https://github.com/happinesslz/DrivePI)
  - **GenieDrive: Towards Physics-Aware Driving World Model with 4D Occupancy Guided Video Generation** *(CVPR 2026)* — 紧凑三平面压缩体积减少 `42%`，仅 `3.47M` 参数达到 `41 FPS` 实时推理。 [[arXiv]](https://arxiv.org/abs/2512.12751) [[Code]](https://github.com/Huster-YZY/GenieDrive)
  - **Fast-ThinkAct: Efficient Vision-Language-Action Reasoning via Verbalizable Latent Planning** *(CVPR 2026)* — 将冗长显式文字思维链蒸馏为紧凑隐空间规划向量，推理延迟最高降低 `89.3%`。 [[arXiv]](https://arxiv.org/abs/2601.09708) [[Project]](https://jasper0314-huang.github.io/fast-thinkact/)
- **常用公开测试集与必测指标**：`Beans` / `PlantVillage`、`CUB-200`、`CIFAR-100`、`Cityscapes`、`MVTec-AD`；必报 **`Top-1 Acc / mIoU ↑`**、推理部署 **`Params (M) ↓`**、**`FLOPs (G) ↓`**、**`Peak VRAM ↓`** 及 GPU/CPU **`FPS ↑`**（绘帕累托前沿图）。
- **普通人怎么做**：0.5B 反超 7B、百万参数跑实时，证明大模型在垂直任务上高达九成算力冗余。最稳的做法是“借大训小”：冻结开源大模型做特征关系对齐蒸馏，或在单卡上设计免训练动态视觉 Token 剪枝与单步隐空间传输。
- **从 0 到 1 实战入口**：[专题首页与 4 页海报](./series/03-distillation-edge/) · [`03_Distillation_Edge_ZeroToOne_Lab.ipynb`](./series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb)（[Colab 一键运行](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb)）· [保姆级手册](./series/03-distillation-edge/TUTORIAL_0_TO_1.md)

---

### 04 · 物理光学与非 RGB 感知
*RGB 之外还有很多信号*

- **开源起步**：[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [DINOv2/v3](https://github.com/facebookresearch/dinov3) · [SAM 3](https://github.com/facebookresearch/sam3) · [Event-based Vision Resources](https://github.com/uzh-rpg/event-based_vision_resources)
- **代表论文**：
  - **Poppy: Polarization-based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation** *(ECCV 2026 Oral & HM · Stony Brook)* — 全程冻结 RGB 基座（0 训练参数），用四向偏振斯托克斯–菲涅尔可微渲染损失在测试时将法线角误差降低 `23–26%`（合成集）/ `6–16%`（真实集）。 [[arXiv]](https://arxiv.org/abs/2603.27891) [[Project]](https://irnkim.github.io/poppy/) [[Code]](https://github.com/irnkim/poppy)
  - **Match-Any-Events: Zero-Shot Motion-Robust Feature Matching Across Wide Baselines for Event Cameras** *(ECCV 2026 · JHU / UPenn)* — 运动合成框架 + 多时间尺度稀疏事件 Token 选择，零样本宽基线事件匹配精度提升 `+37.7%`。 [[arXiv]](https://arxiv.org/abs/2604.18744) [[Code]](https://github.com/spikelab-jhu/Match-Any-Events)
  - **HorizonRelight: Relighting Long-horizon Videos Consistently via Diffusion Transformers** *(ECCV 2026 · NVIDIA)* — 基于扩散 Transformer 的长视频跨帧物理光照与阴影一致重打光。 [[arXiv]](https://arxiv.org/abs/2606.29095) [[Project]](https://research.nvidia.com/labs/sil/projects/horizonrelight/)
- **常用公开测试集与必测指标**：偏振 `DiLiGenT-Pi / DeepSfP / PISR / NeRSP`、事件相机 `DSEC / MVSEC / ECD`、红外可见光 `LLVIP / M3FD`；必报法线 **`MAE (°) ↓ / Median (°) ↓ / % < 11.25° ↑`** 与特征匹配 **`MMA@1–3px (%) ↑`**。
- **普通人怎么做**：`Poppy` 证明非 RGB 模态缺亿级大集，从头硬训不如借 RGB 基座。没有昂贵光学相机完全不耽误：用“物理前向方程仿真 + 公开真实基准集评测”标准范式，把光学/散射方程写成免训练测试时约束或轻量跨模态适配器。
- **从 0 到 1 实战入口**：[专题首页与 4 页海报](./series/04-physics-non-rgb/) · [`04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](./series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb)（[Colab 一键运行](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb)）· [保姆级手册](./series/04-physics-non-rgb/TUTORIAL_0_TO_1.md)

---

### 05 · 第一视角与轻量具身
*从看懂到动手*

- **开源起步**：[LeRobot](https://github.com/huggingface/lerobot) · [OpenVLA](https://github.com/openvla/openvla) · [Ego-Exo4D](https://github.com/facebookresearch/Ego4d)
- **代表论文**（另见上方获奖墙 `NitroGen`）：
  - **VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation** *(CVPR 2026 · NVIDIA)* — 大规模纯视觉域随机化仿真到真机零样本全身操作迁移。 [[arXiv]](https://arxiv.org/abs/2511.15200) [[Project]](https://viral-humanoid.github.io/) [[Code]](https://github.com/NVlabs/GR00T-VisualSim2Real)
  - **EgoEdit: Dataset, Real-Time Streaming Model, and Benchmark for Egocentric Video Editing** *(CVPR 2026 · Snap Research)* — 构建 `100k` 严格保护双手几何的第一视角手物交互视频对，实现单张 GPU 实时流式自回归推理。 [[arXiv]](https://arxiv.org/abs/2512.06065) [[Code]](https://github.com/snap-research/EgoEdit)
  - **XR-Poser: Accurate Egocentric Human Motion Estimation for AR/VR** *(CVPR 2026)* — 面向 AR/VR 窄视野与重度自遮挡的人体三维姿态估计及无标注自动打标。 [[Publications]](https://filipmrc.github.io/publications/)
- **常用公开测试集与必测指标**：第一视角 `Ego-Exo4D / HOI4D / EPIC-KITCHENS / OakInk2`、轻量闭环仿真 `LeRobot PushT / ALOHA Sim / LIBERO`；必报接触功能区 **`Mean L2 (px) ↓ / PCK ↑`**、闭环 **`Success Rate (%) ↑`** 与实时 **`Control Freq (Hz) ↑`**。
- **普通人怎么做**：具身真正的视觉卡脖子点在“剧烈头动+手部自遮挡感知”、“高频闭环掉帧”与“仿真到真实环境域偏移”。没有机械臂也能发硬核工作：专攻第一视角流式抗遮挡接触点追踪，或在轻量仿真里做 VLA 视觉 Token 剪枝与动作分块提速。
- **从 0 到 1 实战入口**：[专题首页与 4 页海报](./series/05-egocentric-embodied/) · [`05_Egocentric_Embodied_ZeroToOne_Lab.ipynb`](./series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb)（[Colab 一键运行](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb)）· [保姆级手册](./series/05-egocentric-embodied/TUTORIAL_0_TO_1.md)

---

### 06 · AI4Science 与专业场景视觉
*通用模型最不擅长的地方*

- **开源起步**：[MedSAM](https://github.com/bowang-lab/MedSAM) (`flaviagiammarino/medsam-vit-base`) · [SAM 3](https://github.com/facebookresearch/sam3) · [FineVision](https://huggingface.co/datasets/HuggingFaceM4/FineVision)
- **代表论文**（另见上方获奖墙 `MoveBench`）：
  - **Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling (ACORN)** *(NeurIPS 2026 Best Paper)* — 按下游科学统计参数期望信息增益分配有限专家复核预算，消除大模型跨域假阳性漂移导致的科学结论失真。 [[arXiv]](https://arxiv.org/abs/2609.25657) [[Code]](https://github.com/timmh/acorn)
  - **MDAE: Masked-Diffusion Autoencoders for 3D Medical Vision Representation Learning** *(CVPR 2026)* — 统一时间条件下并发空间掩码（学宏观解剖结构）与扩散加噪（学细微病灶纹理），显著提升跨模态少样本泛化。 [[PDF]](https://openaccess.thecvf.com/content/CVPR2026/papers/Tu_Masked-Diffusion_Autoencoders_for_3D_Medical_Vision_Representation_Learning_CVPR_2026_paper.pdf) [[Project]](https://jiachentu.github.io/MDAE/)
  - **Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning** *(ECCV 2026)* — 不确定性感知 + 局部区域放大推理与 `KL-Coverage` 强化学习质量评估。 [[arXiv]](https://arxiv.org/abs/2601.02918) [[Code]](https://github.com/EthanLiang99/Zoom-IQA)
  - **FineVision: Open Data Is All You Need** *(NeurIPS 2026 Best Paper · HuggingFaceM4)* — 整合 200+ 来源、去污染清洗的 2400 万条开源多模态语料（185 个子集）。 [[arXiv]](https://arxiv.org/abs/2510.17269) [[Dataset]](https://huggingface.co/datasets/HuggingFaceM4/FineVision)
- **常用公开测试集与必测指标**：医学 `ISIC / Kvasir-SEG / ACDC`、农林与生态 `PlantDoc / Beans / iWildCam / MoveBench`；必报分割 **`Dice (%) ↑ / IoU (%) ↑ / HD95 ↓`**、科学统计 **`Prevalence/Occupancy RMSE ↓`** 与少样本 **`10-Shot Acc (%) ↑`**。
- **普通人怎么做**：两篇 NeurIPS 最佳论文花落生态视觉，证明“不确定性量化 + 跨域无偏科学结论”比暴力堆网络更打动顶会。结合课题组医学、农林病虫害、遥感或工业质检数据做免标签测试时校准、靶向专家复核或掩码–去噪双自监督，顶会与中科院一区顶刊（`TMI / COMPAG / RSE / TII`）双栖通吃。
- **从 0 到 1 实战入口**：[专题首页与 4 页海报](./series/06-ai4science-domain/) · [`06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](./series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb)（[Colab 一键运行](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb)）· [保姆级手册](./series/06-ai4science-domain/TUTORIAL_0_TO_1.md)

---

## 半年推进节奏与投稿时间窗

### 半年执行节奏

| 阶段 | 核心目标 | 落地标准 |
| :--- | :--- | :--- |
| **第 1–2 月** | 跑通基线与评测 | 挑定前文 1 篇开源代表作完整复现，把跑坏的 50 张样本按原因归档。 |
| **第 3–4 月** | 小子集快验原型 | 只用 20% 数据在两周内验证单点改动，可视化没改善立刻换思路。 |
| **第 5–6 月** | 算清效率账成文 | 补齐消融与跨域测试，留足两周打磨首页对比图、表格与引言逻辑。 |

### 四条实验与写作硬习惯
1. **第一天就记全效率账**：除精度指标外，从头同步记录参数量、显存峰值与实际推理 FPS。
2. **先画对比图再写正文**：定性结果对比图与方法示意图一眼能看懂，审稿印象就稳了一半。
3. **消融实验只改单变量**：每加一处设计，都要对应解决前文展示的一类具体失败样本。
4. **代码按开源标准起步**：固定随机种子、数据划分与运行脚本，审稿返修补实验时不返工。

### 2027–2028 投稿时间窗
- **顶会截稿**：`ICCV'27`（2027.03.11 AoE · 香港） · `NeurIPS'27`（2027.05） · `AAAI'28`（2027.08） · `ICLR'28`（2027.09） · `CVPR'28`（2027.11）
- **一区常年可投**：`TPAMI` · `TIP` · `TCSVT` · `PR`
- **垂直领域顶刊**：`TMI` · `MedIA` · `TGRS` · `ISPRS` · `Computers and Electronics in Agriculture`

---

## 系列图文与从 0 到 1 Jupyter 实战代码（全 6 期）

全部六个方向均已配套 **4 张极简纯白画廊导读海报（2700×3600）+ 7 步闯关式新手从 0 到 1 Jupyter 实验代码 + 保姆级实战手册**。所有代码默认采用 **100% 免审核公开权重**、内置国内镜像开关与免手动下载测试数据，单张免费 Colab T4 显卡即可完整跑通并导出 300-DPI 论文消融图：

| 方向专题（含 4 张高清图） | 7 步从 0 到 1 实战 Notebook | 一键云端运行 | 保姆级实战手册 | 核心开源基座与显存占用 |
| :--- | :--- | :---: | :---: | :--- |
| **[01 · VLM 盲区与测试时增强](./series/01-vlm-blind-spots/)** | [`01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`](./series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/01-vlm-blind-spots/TUTORIAL_0_TO_1.md) | `Qwen3-VL-2B` + `Grounding DINO` (~5.5 GB) |
| **[02 · 3D/4D 重建与几何表示](./series/02-3d-4d-geometry/)** | [`02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](./series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/02-3d-4d-geometry/TUTORIAL_0_TO_1.md) | `Depth-Anything-V2` + `TTT / Kabsch` (~1.2 GB) |
| **[03 · 能力蒸馏与端侧小模型](./series/03-distillation-edge/)** | [`03_Distillation_Edge_ZeroToOne_Lab.ipynb`](./series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/03-distillation-edge/TUTORIAL_0_TO_1.md) | `DINOv2-Base` → `0.28M` 端侧学生 (~1.6 GB) |
| **[04 · 物理光学与非 RGB 感知](./series/04-physics-non-rgb/)** | [`04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](./series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/04-physics-non-rgb/TUTORIAL_0_TO_1.md) | `Depth-Anything-V2` + `DINOv2` (~1.4 GB) |
| **[05 · 第一视角与轻量具身](./series/05-egocentric-embodied/)** | [`05_Egocentric_Embodied_ZeroToOne_Lab.ipynb`](./series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/05-egocentric-embodied/TUTORIAL_0_TO_1.md) | `DINOv2-Small` + 内置第一视角闭环 (~1.3 GB) |
| **[06 · AI4Science 与专业场景视觉](./series/06-ai4science-domain/)** | [`06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](./series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/06-ai4science-domain/TUTORIAL_0_TO_1.md) | `MedSAM` + `DINOv2` + `Mini-ACORN` (~1.9 GB) |

---

## 配套 6 页导读海报与高清 PDF

本仓库同时附带一套 6 页极简纯白画廊风高清导读图（2700×3600），适合组会分享或收藏速查：

- 高清合并 PDF 下载：[2027_CV_Newcomer_Posters_6Pages.pdf](./assets/2027_CV_Newcomer_Posters_6Pages.pdf)

| P1 · 封面 | P2 · 写在前面 | P3 · 2026 获奖论文墙 |
| :---: | :---: | :---: |
| ![P1](./assets/posters/2027_CV_Poster_Page_01.png) | ![P2](./assets/posters/2027_CV_Poster_Page_02.png) | ![P3](./assets/posters/2027_CV_Poster_Page_03.png) |

| P4 · 方向 01–03 | P5 · 方向 04–06 | P6 · 动手与投稿 |
| :---: | :---: | :---: |
| ![P4](./assets/posters/2027_CV_Poster_Page_04.png) | ![P5](./assets/posters/2027_CV_Poster_Page_05.png) | ![P6](./assets/posters/2027_CV_Poster_Page_06.png) |

---

## 参与补充

如果你读到了新的**单卡友好、机制干净、有开源代码**的 2026–2027 视觉好工作，欢迎提 Issue 或 PR 一起完善这份清单。

> 选一个小问题，把它做透。
