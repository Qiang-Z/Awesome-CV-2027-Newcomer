# 系列图文 02 · 3D/4D 重建与几何表示

[← 上一期：01 · VLM 盲区](../01-vlm-blind-spots/README.md) · [返回主目录](../../README.md) · [第一篇论文实战总指南](../../BEGINNER_RESEARCH_PLAYBOOK.md) · [下一期：03 · 蒸馏与端侧 →](../03-distillation-edge/README.md)

**从静态慢渲染，到流式可交互三维。**  
本篇是「2027 CV 方向系列」第二期，围绕 **3D/4D 重建与几何表示**，精读 *ZipMap* (CVPR 2026)，结合 ECCV 2026 最佳论文 *Heat Kernel Textures* 与 CVPR 2026 *FunRec*，并提供纯 PyTorch 免 CUDA 编译的新手从 0 到 1 Jupyter 实验代码与实战手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免 C++/CUDA 编译 · 免费 T4 仅需 ~1.2GB 显存）

| 文件 | 用途说明 |
| :--- | :--- |
| [`02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](./02_3D_4D_Geometry_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：涵盖 `Depth-Anything-V2` 尺度对齐与针孔反投影、高光/弱纹理测试时几何补全、Mini-ZipMap $O(N)$ 快速权重状态压缩对比 $O(N^2)$、Mini-FunRec 关节部件分割与 Kabsch SVD 铰链轴线/张角反演 + 仿真 URDF 导出、以及自定义图片导出彩色 `.ply` 点云 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套零门槛环境配置、三维核心公式速查卡（`AbsRel / RMSE / δ1 / CD`）、三条独立论文深化路线、四行标准消融表与审稿追问防御指南 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透一篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据速查（2026 顶会三维新风向）

| 代表工作 | 关键定量指标 | 对单卡研究者的选题启示 |
| :--- | :--- | :--- |
| **ZipMap** *(CVPR'26)* | **700+ 帧 < 10 秒**（~75 FPS），比 `VGGT` 等 $O(N^2)$ 全局注意力快 **> 20×** | 用测试时训练（TTT）快速权重做固定体积场景状态压缩，彻底摆脱多视角序列二次方显存爆炸 |
| **FunRec** *(CVPR'26)* | 可动部件分割最高 **+50 mIoU**，铰链轴角与位姿误差降低 **5–10×** | 从静态死板网格走向可交互关节数字孪生（直接导出 URDF/USD），机器人与 AR 极度刚需 |
| **Heat Kernel Textures** *(ECCV'26 Best Paper)* | 0 UV 接缝畸变，直接在三角流形曲面上定义各向异性测地热核 | 不拼千卡算力，单张消费级 GPU 改进底层三维几何与流形纹理数学原语照样拿最佳论文 |
| **O-Voxel / TRELLIS.2** *(CVPR'26 Best Student)* | 紧凑原生结构化三维潜表示 | 高效紧凑的 3D/4D 隐空间结构化编码比盲目堆体素分辨率更具性价比 |

---

## 本期代表论文与开源代码

1. **ZipMap: Linear-Time Stateful 3D Reconstruction via Test-Time Training** *(CVPR 2026 · Google DeepMind / Cornell / MIT)*  
   [[arXiv]](https://arxiv.org/abs/2603.04385) · [[Project]](https://haian-jin.github.io/ZipMap/) · [[Code]](https://github.com/haian-jin/ZipMap)
2. **Heat Kernel Textures — the Geodesic Gaussians That Do Not Splat (HKTex)** *(ECCV 2026 Best Paper · Imperial College London)*  
   [[arXiv]](https://arxiv.org/abs/2609.07557) · [[Project]](https://circle-group.github.io/research/HeatKernelTextures/) · [[Code]](https://github.com/circle-group/hktex)
3. **FunRec: Reconstructing Functional 3D Scenes from Egocentric Interaction Videos** *(CVPR 2026)*  
   [[arXiv]](https://arxiv.org/abs/2604.05621) · [[Project]](https://functionalscenes.github.io/)
4. **延伸参考**：**O-Voxel / TRELLIS.2** *(CVPR'26 Best Student)* [[arXiv]](https://arxiv.org/abs/2512.14692) [[Code]](https://github.com/microsoft/TRELLIS.2) · **LSRM** *(ECCV'26 HM · Meta)* [[arXiv]](https://arxiv.org/abs/2604.05182) [[Code]](https://github.com/facebookresearch/Large-Sparse-Reconstruction-Model)

---

## 一周最小实验、公开测试集与三个起步题

- **常用免硬件公开基准**：`NYUv2`（室内单目 RGB-D）、`ETH3D / 7-Scenes / DTU`（多视角几何）、`PartNet-Mobility / OPDMulti`（可动关节物体）。
- **一周最小实验**：① 跑通 `Depth-Anything-V2` / `DUSt3R` 最小二乘对齐与针孔反投影；② 归档强反光金属、玻璃与纯白墙面深度塌陷样本；③ 加入边缘保持几何正则修复并对比 `RMSE / δ1`；④ 从开门前后两帧点云用 Kabsch SVD 解算铰链轴线并导出 URDF。
- **三个单卡起步切口**：① **高反光/弱纹理前馈 3D 测试时几何补全**；② **信息增益关键帧门控的线性时间流式状态重建**；③ **纯手机短视频的日常可动部件 URDF 数字孪生**。
