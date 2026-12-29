# 系列图文 02 · 3D/4D 重建与几何表示

[返回主目录](../../README.md)

**从静态慢渲染，到流式可交互三维。**  
本篇是「2027 CV 方向系列」第二期，围绕 **3D/4D 重建与几何表示**，精读 *ZipMap* (CVPR 2026)，结合 ECCV 2026 最佳论文 *Heat Kernel Textures* 与 CVPR 2026 *FunRec*，并提供纯 PyTorch 免 CUDA 编译的新手从 0 到 1 Jupyter 实验代码与实战手册。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb)

### 新手从 0 到 1 上手代码与文档（免 C++/CUDA 编译 · 免费 T4 仅需 ~1.2GB 显存）

| 文件 | 用途说明 |
| :--- | :--- |
| [`02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](./02_3D_4D_Geometry_ZeroToOne_Lab.ipynb) | **7 步闯关式 Jupyter 实验代码**：涵盖 `Depth-Anything-V2` 尺度对齐与针孔反投影、高光/弱纹理测试时几何补全、Mini-ZipMap $O(N)$ 快速权重状态压缩对比 $O(N^2)$、Mini-FunRec 关节部件分割与 Kabsch SVD 铰链轴角解算、以及自定义图片导出彩色 `.ply` 点云 |
| [`TUTORIAL_0_TO_1.md`](./TUTORIAL_0_TO_1.md) | **新手从 0 到 1 实战手册**：三套零门槛环境配置、三维核心公式白话拆解、三条独立论文深化路线与常见报错急救表 |
| [`requirements.txt`](./requirements.txt) | 一键依赖清单 |

---

## 图文预览（3:4 高清 · 2700×3600）

| P1 · 封面 | P2 · 读透一篇 | P3 · 另外两篇 | P4 · 单卡上手 |
| :---: | :---: | :---: | :---: |
| ![P1](./p1_cover.png) | ![P2](./p2_deep_dive.png) | ![P3](./p3_papers.png) | ![P4](./p4_starter.png) |

---

## 核心实测数据与代表论文

1. **ZipMap: Linear-Time Stateful 3D Reconstruction via Test-Time Training** *(CVPR 2026 · Google DeepMind / Cornell / MIT)*  
   用测试时训练（TTT）层把整组图像压缩进紧凑隐状态，在单张 H100 上不到 10 秒完成 700+ 帧重建（75 FPS），比 `VGGT` 等 $O(N^2)$ 基线快 **20 倍以上**，并支持实时场景状态查询（State Query）与流式重建。  
   [[arXiv]](https://arxiv.org/abs/2603.04385) · [[Project]](https://haian-jin.github.io/ZipMap/) · [[Code]](https://github.com/haian-jin/ZipMap)

2. **Heat Kernel Textures — the Geodesic Gaussians That Do Not Splat (HKTex)** *(ECCV 2026 Best Paper · Imperial College London)*  
   基于离散黎曼几何，直接在三角网格曲面上定义各向异性测地热核与流形自适应加密/剪枝，彻底消除传统 UV 展开的接缝、拉伸畸变与空间浪费。  
   [[arXiv]](https://arxiv.org/abs/2609.07557) · [[Project]](https://circle-group.github.io/research/HeatKernelTextures/) · [[Code]](https://github.com/circle-group/hktex)

3. **FunRec: Reconstructing Functional 3D Scenes from Egocentric Interaction Videos** *(CVPR 2026)*  
   无需受控采集或 CAD 先验，直接从日常第一视角 RGB-D 人手交互视频中发现可动部件、估计运动学铰链参数并导出仿真兼容的 URDF/USD 网格（部件分割最高 **+50 mIoU**，关节与位姿误差降低 **5–10 倍**）。  
   [[arXiv]](https://arxiv.org/abs/2604.05621) · [[Project]](https://functionalscenes.github.io/)

4. **延伸参考**：
   - **O-Voxel / TRELLIS.2** *(CVPR 2026 Best Student Paper)*：[[arXiv]](https://arxiv.org/abs/2512.14692) · [[Code]](https://github.com/microsoft/TRELLIS.2)
   - **LSRM** *(ECCV 2026 HM · Meta)*：[[arXiv]](https://arxiv.org/abs/2604.05182) · [[Code]](https://github.com/facebookresearch/Large-Sparse-Reconstruction-Model)
