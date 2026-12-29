# 系列图文 05 · 第一视角与轻量具身

[← 上一期：04 · 物理与非 RGB](../04-physics-non-rgb/README.md) · [返回主目录](../../README.md) · [第一篇论文实战总指南](../../BEGINNER_RESEARCH_PLAYBOOK.md) · [下一期：06 · AI4Science 与专业视觉 →](../06-ai4science-domain/README.md)

**从看懂第一视角，到毫秒级闭环动手。**  
本篇是「2027 CV 方向系列」第五期，围绕 **第一视角视觉与轻量具身智能**，精读 CVPR 2026 的 *EgoEdit*（100k 第一视角手物交互视频对与单卡实时流式推理）与 *VIRAL*（大规模纯视觉 Sim-to-Real 全身操作迁移），结合 *NitroGen*（CVPR 2026 提名 · 开源通用交互视觉–动作基座）与 *XR-Poser*（AR/VR 窄视野重度自遮挡全身姿态估计），并提供零真机、零 MuJoCo/C++ 编译踩坑即可在单卡 3 分钟跑完的从 0 到 1 Jupyter 实战代码与手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.3GB 显存 · 无需真机械臂或 C++ 编译）

| 文件 | 用途说明 |
| :--- | :--- |
| [`05_Egocentric_Embodied_ZeroToOne_Lab.ipynb`](./05_Egocentric_Embodied_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：纯 Python 内置第一视角手物交互与闭环桌面抓取环境，基于冻结 `DINOv2-Small` 跑通流式头动逆向对齐抗遮挡功能区（Affordance）追踪、前景背景原型余弦显著性 VLA Token 剪枝（256→32）+ 4 步动作分块高频加速、以及 `VIRAL` 风格纯视觉 Sim-to-Real 零样本鲁棒迁移 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、Soft-Argmax / `PCK` / `Control Hz` 公式速查卡、没有真机械臂如何发顶会、四行标准消融表与审稿追问防御指南 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透两篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据速查（CVPR 2026 第一视角与具身视觉信号）

| 代表工作 | 核心数据规模与算力形态 | 解决的视觉卡脖子痛点 |
| :--- | :--- | :--- |
| **EgoEdit** *(CVPR'26 · Snap)* | **100k** 第一视角手物交互视频对（`EgoEditData`）+ **单 GPU 实时流式**自回归推理 | 显式保护前景双手几何与遮挡边界，在剧烈头动（Egomotion）下维持跨帧时序一致性 |
| **VIRAL** *(CVPR'26 · NVIDIA)* | 仿真器大规模纯视觉域随机化 → 零样本真机迁移 | 摆脱脆弱真机奖励工程，直接以视觉输入跨越光照、背景与材质 Sim-to-Real 鸿沟 |
| **NitroGen** *(CVPR'26 HM)* | 开源通用视觉–动作基础模型（NVIDIA / Stanford / Caltech） | 验证大规模交互视频与动作预训练可赋予智能体跨环境实时闭环泛化操控力 |
| **XR-Poser** *(CVPR'26)* | 头显窄身体视野（Limited FoV）+ 无标注自动打标 | 攻克 AR/VR 头戴视角下重度肢体自遮挡的三维人体运动恢复 |

---

## 本期代表论文与开源代码

1. **EgoEdit: Dataset, Real-Time Streaming Model, and Benchmark for Egocentric Video Editing** *(CVPR 2026 · Snap Research)* — [[arXiv]](https://arxiv.org/abs/2512.06065) · [[Code]](https://github.com/snap-research/EgoEdit)
2. **VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation** *(CVPR 2026 · NVIDIA)* — [[arXiv]](https://arxiv.org/abs/2511.15200) · [[Project]](https://viral-humanoid.github.io/) · [[Code]](https://github.com/NVlabs/GR00T-VisualSim2Real)
3. **NitroGen: An Open Foundation Model for Generalist Gaming Agents** *(CVPR 2026 Honorable Mention · NVIDIA / Stanford / Caltech)* — [[arXiv]](https://arxiv.org/abs/2601.02427) · [[Project]](https://nitrogen.minedojo.org/) · [[Code]](https://github.com/MineDojo/NitroGen)
4. **XR-Poser: Accurate Egocentric Human Motion Estimation for AR/VR** *(CVPR 2026)* — [[Project & Publications]](https://filipmrc.github.io/publications/)

---

## 一周最小实验、公开测试集与三个起步题

- **免真机公开标准生态**：第一视角手物交互 `Ego-Exo4D / HOI4D / EPIC-KITCHENS-100 / OakInk2`；单卡轻量闭环基准 `HuggingFace LeRobot (PushT / ALOHA Sim) / LIBERO / OpenVLA`。
- **一周最小实验**：① 提取第一视角接近抓取序列的冻结 `DINOv2` 空间特征；② 量化手掌遮挡 60%+ 与剧烈头动下单帧功能区定位的崩塌；③ 引入逆向头动对齐与遮挡门控流式记忆观察 `PCK@14px` 跃升；④ 对比 `256 Tokens 单步解码` 与 `Top-32 显著 Token + 4 步动作分块` 的闭环 `Control Hz` 及视觉域随机化 `Real-OOD` 成功率。
- **三个单卡起步切口**：① **流式抗遮挡第一视角手物接触热区预测**；② **语言与本体引导的开源 VLA 动态 Token 压缩提帧率**；③ **保护前景手物边界的生成式/频域视觉 Sim-to-Real 增强**。
