# 系列图文 01 · VLM 盲区与测试时增强

[返回主目录](../../README.md) · [第一篇论文实战总指南](../../BEGINNER_RESEARCH_PLAYBOOK.md) · [下一期：02 · 3D/4D 重建与几何表示 →](../02-3d-4d-geometry/README.md)

**模型认得出狗，却数不清腿。**  
本篇是「2027 CV 方向系列」的第一期，围绕 **VLM 盲区与测试时增强**，精读 *Vision Language Models are Biased* (ICLR 2026)，并结合 CVPR 2026 的 *Perceval* 与 *Monet*，给出一份单卡可跑通的一周最小实验和三个起步选题。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（单张免费 T4 可跑通）

| 文件 | 用途说明 |
| :--- | :--- |
| [`01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`](./01_VLM_BlindSpots_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：涵盖 `Qwen3-VL-2B` 单图/批量评测、错例归档、`GroundingDINO` 自动抠图计数（可选 `SAM 3`）、免训练视觉对比解码（VCD）、Mini-Perceval 声明核查重生成、效率账导出与自定义数据集模板 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：Colab / AutoDL 国内镜像 / 本地 Conda 三套环境搭建、指标白话拆解、如何深化成独立小论文及 6 个常见报错急救表 |
| [`requirements.txt`](./requirements.txt) | 本地或 AutoDL 服务器一键安装依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透一篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据（VLMBias）

来源：*Vision Language Models are Biased*（[项目页](https://vlmsarebiased.github.io/) · [arXiv:2505.23941](https://arxiv.org/abs/2505.23941)）。

| 实验设定 | 关键结果 | 说明 |
| :--- | :--- | :--- |
| 原图 vs 改图计数（5 个前沿 VLM） | **100%** → **17.05%** | Gemini-2.5 Pro、o3、o4-mini、Sonnet-3.7、GPT-4.1；改了一条腿或一道条纹后大幅跌落 |
| 错答分布（Bias rate） | **75.70%** | 改图上的答案恰为记忆里的标准值 |
| 动物域平均准确率 | **2.12%** | 同一任务人类观察 2 秒可达 **93.75%** |
| 是非题（“这是四条腿的动物吗”） | **100%** → **25.11%** | 多数模型仍对五条腿动物回答 Yes |
| LLaVA-OneVision 线性探针 | **95.26%** → **49.71%** | 视觉编码器已编码第五条腿，语言端输出接近随机 |
| 移除背景（仅保留待计数区域） | **17.05%** → **38.14%** | 偏置率同步由 **75.70%** 降至 **35.12%** |
| 提示词干预 | **+1.87** / **+2.70** | “别靠常识” +1.87，“再检查一遍” +2.70；往图里写品牌名反而 **−4.49** |
| 指向计数型小模型 vs 闭源均值 | **33.27%**（Moondream-2B） vs **17.05%** | 指向型模型均值 **36.02%**，明显高于 5 个闭源模型 |
| 开源模型规模对比（Qwen2.5-VL） | **7B**: 16.62% / 偏置 52.56%<br>**72B**: 13.87% / 偏置 67.94% | 参数越大，在反事实图上越倾向“背答案” |

---

## 本期三篇代表论文

1. **Vision Language Models are Biased** *(ICLR 2026 · KAIST et al.)*  
   构建反事实基准 VLMBias（已接入 `lmms-eval` / `VLMEvalKit` / `EvalScope`），定位出语言先验压制视觉证据的问题。  
   [[arXiv]](https://arxiv.org/abs/2505.23941) · [[Project]](https://vlmsarebiased.github.io/) · [[Code]](https://github.com/anvo25/vlms-are-biased)

2. **Improving Vision-language Models with Perception-centric Process Reward Models (Perceval)** *(CVPR 2026 · RUC)*  
   从回答中抽取与图像相关的声明，逐条与图像核对并做 token 级错误定位；推理期可直接截断出错片段并重生成或反思，效果优于多数投票。  
   [[arXiv]](https://arxiv.org/abs/2604.24583) · [[Code]](https://github.com/RUCAIBox/Perceval)

3. **Monet: Reasoning in Latent Visual Space Beyond Images and Language** *(CVPR 2026)*  
   不在纯文本思维链里推理，而是通过隐空间视觉表征进行连续思考。  
   [[arXiv]](https://arxiv.org/abs/2511.21395) · [[Code]](https://github.com/NOVAglow646/Monet)

---

## 一周最小实验与三个起步题

### 一周最小实验（单卡可跑）
1. 使用 [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) 在 VLMBias 上评测 [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) 2B / 8B，同时记录准确率与“背答案率”。
2. 每个子域挑 20 张典型错例归档。
3. 使用 [SAM 3](https://github.com/facebookresearch/sam3) 先把待计数的目标区域抠出，再喂给同一个冻结模型。
4. 对比两组指标，画一张前后对比图。

### 三个起步切口
1. **真抠图而非提示词**：论文附录（A.20）显示“先定位再数”的纯文本提示效果不显著，外接分割做真实裁剪才有效——适合做免训练的抠图–计数管线。
2. **视觉证据优先解码**：既然视觉编码器特征里已经有正确答案，可以在推理期设计对比或加权解码策略，压低语言先验权重。
3. **声明级自检**：借鉴 Perceval 思路，抽取模型回答中的计数声明，调用检测器逐条核验，不一致时截断重生成。

> 换成你自己的专业数据同样成立：果实计数、细胞计数、工业零件计数。
