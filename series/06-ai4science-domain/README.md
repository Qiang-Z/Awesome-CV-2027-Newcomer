# 系列图文 06 · AI4Science 与专业场景视觉

[← 上一期：05 · 第一视角与具身](../05-egocentric-embodied/README.md) · [返回主目录](../../README.md) · [第一篇论文实战总指南](../../BEGINNER_RESEARCH_PLAYBOOK.md)

**通用模型最盲的地方，正是专业视觉的金矿。**  
本篇是「2027 CV 方向系列」第六期（收官篇），围绕 **AI4Science 与专业场景视觉（医学影像 / 智慧农林 / 生态遥感 / 工业质检）**，精读 NeurIPS 2026 最佳论文 *Targeted Review (ACORN)*（按科学信息增益分配有限专家复核精力），结合 CVPR 2026 *MDAE*（三维医学影像空间掩码 + 扩散去噪双目标自监督）、ECCV 2026 *Zoom-IQA*（不确定性感知与局部放大区域推理）及 NeurIPS 2026 E&D 最佳论文 *MoveBench*（2.6M 野生动物轨迹 + 160 层环境因子），并提供免申请权重即可在单卡 3 分钟跑通的从 0 到 1 Jupyter 实战代码与手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免费 T4 仅需 ~1.9GB 显存 · 100% 公开免申请权重）

| 文件 | 用途说明 |
| :--- | :--- |
| [`06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](./06_AI4Science_Domain_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：基于开源 `MedSAM`（`flaviagiammarino/medsam-vit-base`）与 `DINOv2-Small`，完整跑通免标签跨设备/跨场景测试时分割校准（偏场消除 + 香农熵不确定性多框集成，同时评估 `Dice ↑ / IoU ↑ / HD95 ↓`）、`Mini-ACORN` 靶向专家复核无偏科学统计（含经验偏差与 RMSE 分解）、以及 `Mini-MDAE` 空间掩码+扩散去噪双目标 10-shot 专业微纹理自监督 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套环境配置、顶会+中科院一区行业顶刊双栖投稿逻辑、`Dice / HD95` 与 `ACORN` 无偏重要性估计公式速查卡、四行标准消融表与审稿追问防御指南 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透一篇 | P3 · 另外三篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据速查（2026 顶会最佳论文与专业视觉风向）

| 代表工作 | 奖项与核心规模 | 为什么对垂直学科课题组极具参考价值 |
| :--- | :--- | :--- |
| **Targeted Review (ACORN)** *(NeurIPS'26 Best Paper)* | 最佳论文 · 红外相机与生物声学大规模生态普查 | 证明直接拿未校准 AI 分数做科学统计会因跨域假阳性严重失真；按信息增益靶向分配少量专家复核即可无偏还原真实科学参数 |
| **MoveBench** *(NeurIPS'26 E&D Best Paper)* | **2.6M** GPS 定位 · **147** 项研究 · **110** 物种 · **160** 层环境图层 | 多尺度时空环境因子与视觉/轨迹观测融合成为生态与遥感顶会新标杆 |
| **MDAE** *(CVPR'26)* | 3D 脑 MRI 体数据自监督（掩码 + 扩散去噪并发） | 同时捕获宏观解剖结构与微细病灶纹理，专克医学/农林/显微“无标注图多、精标样本极少”痛点 |
| **Zoom-IQA** *(ECCV'26)* | 不确定性感知 + `GR-IQA` 局部区域放大 + `KL-Coverage` RL | 告别全局笼统打分，通过局部高风险瑕疵区域放大推理提升细粒度质检与画质评估可信度 |
| **FineVision** *(NeurIPS'26 Best Paper)* | **24M** 清洗样本 · **185** 子集 · 针对 **66** 个公开基准去污染 | 开源高质量清洗数据即可训出强基座，为专业垂直领域构建干净微调集提供标准范本 |

---

## 本期代表论文与开源代码

1. **Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling (ACORN)** *(NeurIPS 2026 Best Paper · Haucke, Harrell, Kay, Clapp, Beery)* — [[arXiv]](https://arxiv.org/abs/2609.25657) · [[Code]](https://github.com/timmh/acorn)
2. **MDAE: Masked-Diffusion Autoencoders for 3D Medical Vision Representation Learning** *(CVPR 2026)* — [[CVPR OpenAccess PDF]](https://openaccess.thecvf.com/content/CVPR2026/papers/Tu_Masked-Diffusion_Autoencoders_for_3D_Medical_Vision_Representation_Learning_CVPR_2026_paper.pdf) · [[Project]](https://jiachentu.github.io/MDAE/)
3. **Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning** *(ECCV 2026 · S-Lab NTU)* — [[arXiv]](https://arxiv.org/abs/2601.02918) · [[Code]](https://github.com/EthanLiang99/Zoom-IQA)
4. **MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting** *(NeurIPS 2026 E&D Best Paper · MIT et al.)* — [[arXiv]](https://arxiv.org/abs/2609.15780) · [[Code]](https://github.com/justinkay/movebench)
5. **FineVision: Open Data Is All You Need** *(NeurIPS 2026 Best Paper · HuggingFaceM4)* — [[arXiv]](https://arxiv.org/abs/2510.17269) · [[Dataset]](https://huggingface.co/datasets/HuggingFaceM4/FineVision)

---

## 一周最小实验、双栖投稿出口与三个起步题

- **常用公开专业测试集**：医学 `ISIC / Kvasir-SEG / ACDC / Prostate MRI`；农林与生态 `PlantDoc / Beans / Citrus / iWildCam / MoveBench`；工业质检 `MVTec-AD / VisA`。
- **顶会 + 中科院一区顶刊双栖出口**：`CVPR / ECCV / ICCV / NeurIPS / MICCAI` + `IEEE TMI / MedIA`（医学）、`COMPAG / Plant Phenomics`（农林）、`RSE / IEEE TGRS / ISPRS`（遥感）、`IEEE TII / TIM`（工业检测）。
- **三个单卡起步切口**：① **Lab-to-Field / 跨医院免标签测试时偏场与不确定性分割校准**；② **人机协同靶向专家复核无偏发病率/良率/物种统计（`ACORN` 蓝海迁移）**；③ **无标注专业影像的掩码+扩散去噪双目标少样本自监督**。
