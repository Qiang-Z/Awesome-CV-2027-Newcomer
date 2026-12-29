# 系列图文 06 · AI4Science 与专业场景视觉

[返回主目录](../../README.md)

**通用模型最盲的地方，正是专业视觉的金矿。**  
本篇是「2027 CV 方向系列」第六期（收官篇），围绕 **AI4Science 与专业场景视觉（医学影像 / 智慧农林 / 生态遥感 / 工业质检）**，精读 NeurIPS 2026 最佳论文 *Targeted Review (ACORN)*（按科学信息增益分配有限专家复核精力），结合 CVPR 2026 *MDAE*（三维医学影像空间掩码 + 扩散去噪双目标自监督）、ECCV 2026 *Zoom-IQA*（不确定性感知与局部放大区域推理）及 NeurIPS 2026 E&D 最佳论文 *MoveBench*（2.6M 野生动物轨迹 + 160 层环境因子），并提供免申请权重即可在单卡 3 分钟跑通的从 0 到 1 Jupyter 实战代码与手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.9GB 显存 · 100% 公开免申请权重）

| 文件 | 用途说明 |
| :--- | :--- |
| [`06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](./06_AI4Science_Domain_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：基于开源 `MedSAM`（`flaviagiammarino/medsam-vit-base`）与 `DINOv2-Small`，完整跑通免标签跨设备/跨场景测试时分割校准（偏场消除 + 香农熵不确定性多框集成）、`Mini-ACORN` 靶向专家复核无偏科学统计、以及 `Mini-MDAE` 空间掩码+扩散去噪双目标 10-shot 专业微纹理自监督 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、顶会+中科院一区行业顶刊双栖投稿逻辑、三大核心方法数学白话拆解、三条独立论文深化路线与常见报错急救表 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透一篇 | P3 · 另外三篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据与代表论文

1. **Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling** *(NeurIPS 2026 Best Paper · Timm Haucke, Lauren Harrell, Justin Kay, Mary Clapp, Sara Beery)*  
   提出 **ACORN** 框架，揭示在大规模野外红外相机与生物声学科学普查中直接使用未校准分类分数会导致下游占有率结论严重有偏；通过将有限人类专家复核预算精准投向对下游科学统计参数期望信息增益最大的样本，以极小人工成本还原无偏科学结论。  
   [[arXiv]](https://arxiv.org/abs/2609.25657) · [[Code]](https://github.com/timmh/acorn)

2. **MDAE: Masked-Diffusion Autoencoders for 3D Medical Vision Representation Learning** *(CVPR 2026)*  
   在统一的时间条件自监督框架下对 3D 脑部 MRI 同时施加空间掩码（学习宏观解剖结构一致性）与扩散噪声腐蚀（学习可见块细粒度病灶纹理），在跨模态医学影像泛化上显著优于单一掩码或单一去噪预训练。  
   [[CVPR OpenAccess PDF]](https://openaccess.thecvf.com/content/CVPR2026/papers/Tu_Masked-Diffusion_Autoencoders_for_3D_Medical_Vision_Representation_Learning_CVPR_2026_paper.pdf) · [[Project]](https://jiachentu.github.io/MDAE/)

3. **Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning** *(ECCV 2026 · S-Lab NTU)*  
   结合不确定性感知、局部区域放大推理（`GR-IQA`）以及带 `KL-Coverage` 覆盖正则项的强化学习策略，显著提升细粒度局部瑕疵与图像质量评估可靠性。  
   [[arXiv]](https://arxiv.org/abs/2601.02918) · [[Code]](https://github.com/EthanLiang99/Zoom-IQA)

4. **MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting** *(NeurIPS 2026 Evaluations & Datasets Best Paper · MIT et al.)*  
   整合 **147** 项追踪研究、**110** 个物种、**800** 只动物的 **260 万**条 GPS 定位轨迹与 **160** 层多尺度环境栅格图层。  
   [[arXiv]](https://arxiv.org/abs/2609.15780) · [[Code]](https://github.com/justinkay/movebench)
