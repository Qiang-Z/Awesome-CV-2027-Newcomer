# 从 0 到 1 上手 3D/4D 重建与几何表示：新手实战手册

配套代码：[`02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](./02_3D_4D_Geometry_ZeroToOne_Lab.ipynb)  
依赖清单：[`requirements.txt`](./requirements.txt)  
返回本系列首页：[`README.md`](./README.md)

很多刚接触三维视觉（3D/4D Vision）的同学容易被两件事卡住：一是部分 Gaussian Splatting / CUDA 自定义算子在 Windows 或旧驱动上编译报错；二是动辄几十 GB 的室内扫描数据集下载太慢。本手册配套的 Notebook 全程基于 **纯 PyTorch + Hugging Face 免申请公开基座（`Depth-Anything-V2-Small`，仅 24.8M 参数）**，无需编译任何 C++/CUDA 扩展，在单张免费 Colab T4（甚至笔记本 CPU）上几分钟就能跑完从“二维像素反投影三维点云”到三个前沿课题原型的全部流程。

---

## 一、零门槛环境准备（三选一）

### 方案 A：Google Colab 免费版（推荐纯新手）
1. 点击一键打开链接：  
   [在 Google Colab 中打开 `02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb)
2. 顶部菜单点击 **`代码执行程序 (Runtime)` → `更改运行时类型 (Change runtime type)` → 选择 `T4 GPU`**。
3. 从 `Step 0.1` 开始依次点击播放键运行（峰值显存仅约 **1.2 GB**）。

### 方案 B：国内算力云（AutoDL / 矩池云 / 校园网服务器）
```bash
git clone https://github.com/Qiang-Z/Awesome-CV-2027-Newcomer.git
cd Awesome-CV-2027-Newcomer/series/02-3d-4d-geometry
pip install -r requirements.txt
```
打开 Notebook 后，在 `Step 0.1` 中将 **`USE_HF_MIRROR = True`** 打开（`INSTALL_PACKAGES = False`），即可自动通过国内镜像下载 `Depth-Anything-V2-Small` 权重。

### 方案 C：本地电脑 + 三维点云查看器
- 按 `requirements.txt` 安装 Python 依赖并启动 `jupyter lab`。
- 建议顺手装一个免费轻量点云查看软件 **MeshLab** 或 **CloudCompare**：你在 `Step 7` 生成的彩色 `.ply` 点云文件拖进去就能鼠标拖拽 360° 观察三维结构。

---

## 二、核心三维概念白话拆解（跑代码前先通透这 4 点）

1. **为什么单目深度预测要先做“最小二乘尺度对齐（Scale-Shift Alignment）”？**  
   单张 RGB 照片本身存在尺度歧义（玩具汽车近拍和真汽车远拍在像素上长一样），因此通用单目模型输出的是**相对逆深度（视差 Disparity）**。在 `Step 1.1` 的 `align_disparity_to_metric_depth()` 中，我们用标准 MiDaS 最小二乘协议把预测视差线性对齐到米制逆深度，再取倒数评算真实误差——这是所有单目/前馈 3D 论文的标准评测动作。

2. **二维深度图是怎么变成三维点云 `(X, Y, Z)` 的？**  
   只要知道针孔相机焦距 $(f_x, f_y)$ 和图像中心 $(c_x, c_y)$，每个像素 $(u, v)$ 乘上它的深度 $Z$ 就能直接反投影回三维空间：
   $$X = \frac{(u - c_x)\,Z}{f_x}, \quad Y = \frac{(v - c_y)\,Z}{f_y}, \quad Z = Z$$
   `Step 1.1` 的 `backproject_depth_to_pointcloud()` 用 6 行向量化代码实现了这一公式。

3. **为什么 `ZipMap` (CVPR'26) 能把 750 帧重建从 200 秒压到 10 秒内？**  
   以 `VGGT` 为代表的全局多视角 Transformer 把所有帧的图像块拼在一起做两两自注意力，帧数翻 10 倍，计算量翻 **100 倍（$O(N^2)$）**。`ZipMap` 改用 **测试时训练（Test-Time Training, TTT）**：每来一帧只更新一个固定大小的“快速权重隐状态矩阵” $W_{\text{state}}$，把复杂度降回 **$O(N)$ 线性时间**，而且之后想看哪个新角度，直接拿新视角射线乘这个状态矩阵（`State Query`）就能查出深度。你在 `Step 4` 会亲手画出这条 $O(N^2)$ vs $O(N)$ 耗时分叉曲线。

4. **为什么 `FunRec` (CVPR'26) 强调“功能性三维重建（Functional 3D）”？**  
   建出一座死板的静态房子远远不够，具身机器人需要知道柜门绕哪根轴转、抽屉往哪个方向拉。你在 `Step 5` 会用 **Kabsch SVD 刚体配准 + 罗德里格斯旋转轴角分解**，从开门前后的两帧三维点云中直接算出旋转铰链轴向量与开门度数。

---

## 三、Notebook 七步通关与读数指南

| 步骤 | 代码模块 | 重点观察指标与现象 |
| :--- | :--- | :--- |
| **Step 0** | 环境与目录初始化 | 确认创建 `outputs_3d_lab/` 与 `exported_pointclouds/`。 |
| **Step 1** | 几何基座 + 难材质渲染 | 观察第四张 `绝对误差图`：在金属/玻璃过曝高光斑和纯白墙面处，基座预测深度是否出现了明显局部凹陷或鼓包。 |
| **Step 2** | 理想纹理 vs 反光弱纹理评测 | 对比 `0_CleanTexture` 与 `1_HardScene` 的 `RMSE (m) ↓` 和 `Delta1 (%) ↑` 落差，检查归档在 `failure_cases/` 里的最差样本。 |
| **Step 3** | 起步题 ①：测试时几何补全 | 观察加入边缘停止权重引导平滑后，`RMSE` 与三维点云误差 `Point3D_L1` 的下降幅度，且真实箱体边界未被模糊。 |
| **Step 4** | 起步题 ②：Mini-ZipMap 状态压缩 | 观察当输入视角数 $N$ 从 `8` 涨到 `128` 时，$O(N^2)$ 耗时陡增，而固定维度的 `Stateful TTT` 呈平缓直线且新视角查询误差随帧数增多稳步下降。 |
| **Step 5** | 起步题 ③：Mini-FunRec 关节拟合 | 检查打印的 `可动部件分割 IoU`（通常 >98%）以及 `估计张角` 与真实 `35.0°` 之间的误差（通常 <0.3°）。 |
| **Step 6** | 效率账与论文双柱状图 | 查看导出的 `geometry_ablation_summary.csv` 与 300-DPI `3d_specular_refinement_ablation.pdf`。 |
| **Step 7** | 自定义图片导出 `.ply` 点云 | 把你自己的照片放入 `my_custom_3d_images/`，下载生成的 `.ply` 用 MeshLab 查看三维立体几何。 |

---

## 四、如何从这份练习代码深化成独立小论文？

1. **路线 1：专攻“高反光 / 透明 / 弱纹理材质”的前馈 3D 几何修复**
   - **实验升级**：把基座从单目 `Depth Anything V2` 换成双目/多视角前馈点云基座 `DUSt3R`（`naver/dust3r`）或 `VGGT`（`facebookresearch/vggt`）。
   - **核心切口**：利用多视角光度不一致性自动检出镜面高光区（因为镜面高光随视角移动，不符合朗伯漫反射一致性！），在测试时用邻域曲面法线先验替代高光区错误匹配点，在公开室内/工业金属件数据集上测 `Chamfer Distance` 与 `Normal MAE`。

2. **路线 2：轻量流式场景记忆与冗余帧剪枝**
   - **核心切口**：长视频里相邻帧高度重叠。在 `ZipMap` 式在线状态更新前加入 **几何信息增益门控（Information-Gain Keyframe Gate）**——只让带来新视差与新遮挡区域的关键帧更新快速权重，在保持重建精度的同时进一步降低流式延迟与状态遗忘。

3. **路线 3：日常手机视频的可动部件数字孪生（无 RGB-D 传感器）**
   - **核心切口**：`FunRec` 原文依赖 RGB-D 视频；你可以用手机拍两段日常开抽屉、翻书、转椅子的纯 RGB 短视频，先用 `DUSt3R` / `ZipMap` 恢复统一尺度点云，再用 `SAM 3` 跟踪可动部件掩码 + `Step 5` 的运动学轴角拟合导出可直接进物理仿真器的 URDF 模型。

---

## 五、代表论文官方仓库全量复现入口

```bash
# 1. ZipMap (CVPR 2026 · 线性时间有状态三维重建)
git clone https://github.com/haian-jin/ZipMap.git

# 2. Heat Kernel Textures (ECCV 2026 Best Paper · 无 UV 测地热核纹理)
git clone https://github.com/circle-group/hktex.git

# 3. TRELLIS.2 / O-Voxel (CVPR 2026 Best Student Paper · 结构化三维生成潜表示)
git clone https://github.com/microsoft/TRELLIS.2.git

# 4. LSRM (ECCV 2026 HM · 扩展上下文高保真物体稀疏重建)
git clone https://github.com/facebookresearch/Large-Sparse-Reconstruction-Model.git
```

---

## 六、新手常见报错急救表（FAQ）

1. **下载 `Depth-Anything-V2-Small-hf` 超时**：在 `Step 0.1` 开启 `USE_HF_MIRROR = True` 后重启内核再跑。
2. **反投影出来的 `.ply` 点云在软件里看是上下颠倒的**：图像坐标系 $v$ 轴向下为正，而三维右手系通常 $Y$ 向上、相机朝 $-Z$ 看；`Step 7.1` 导出时已自动做了 `(X, -Y, -Z)` 翻转对齐主流查看器。
3. **用自己拍的照片转 `.ply` 时前景背景拉伸比例偏大**：单张未知内参照片没有真实物理深度标尺，可在 `Step 7.1` 调节 `fx, fy`（默认 `260` 对应 256 分辨率，高清图按图像宽度 $W \times 0.9$ 设置焦距最自然）。
4. **Kabsch SVD 算出的旋转矩阵行列式为 `-1`（变成了镜像反射）**：`Step 5.1` 已内置 `if np.linalg.det(R) < 0: Vt[-1, :] *= -1` 反射修正，移植代码时务必保留这三行。
5. **在 `Step 4` 调大 `TOKENS_PER_FRAME` 或 `Frames (N)` 时爆显存**：这恰恰复现了 $O(N^2)$ 全帧拼接的显存瓶颈！把 `frame_counts` 上限控制在 `128` 以内即可在 15GB T4 上安全对比。
6. **想换更大的深度底座**：把 `Step 1.1` 下拉框切到 `depth-anything/Depth-Anything-V2-Base-hf` 或 `Large-hf` 即可无缝切换，其余代码一行不用改。

---

## 七、三维视觉核心指标公式速查卡与审稿防御指南

### 1. 单目/多视角深度、点云与关节重建标准指标定义
写 3D 论文实验章节时，务必与 CVPR/ECCV 社区统一以下精确公式（设有效像素数为 $M$，对齐后预测深度为 $\hat{d}_i$，真值深度为 $d_i^*$）：

- **绝对相对误差（AbsRel ↓）与均方根误差（RMSE ↓）**：
  $$\mathrm{AbsRel} = \frac{1}{M}\sum_{i=1}^{M}\frac{|\hat{d}_i - d_i^*|}{d_i^*}, \qquad \mathrm{RMSE} = \sqrt{\frac{1}{M}\sum_{i=1}^{M}(\hat{d}_i - d_i^*)^2}$$
- **阈值内点准确率（$\delta_1 < 1.25$ ↑）**：
  $$\delta_1 = \frac{1}{M}\sum_{i=1}^{M}\mathbb{I}\!\left(\max\!\left(\frac{\hat{d}_i}{d_i^*},\,\frac{d_i^*}{\hat{d}_i}\right) < 1.25\right) \times 100\%$$
- **三维点云倒角距离（Chamfer Distance, CD ↓）**：设预测点云 $\mathcal{P}$ 与真值点云 $\mathcal{Q}$，
  $$\mathrm{CD}(\mathcal{P}, \mathcal{Q}) = \frac{1}{|\mathcal{P}|}\sum_{\mathbf{p}\in\mathcal{P}}\min_{\mathbf{q}\in\mathcal{Q}}\|\mathbf{p}-\mathbf{q}\|_2 + \frac{1}{|\mathcal{Q}|}\sum_{\mathbf{q}\in\mathcal{Q}}\min_{\mathbf{p}\in\mathcal{P}}\|\mathbf{p}-\mathbf{q}\|_2$$
- **可动关节两项核心误差（`FunRec` 标准）**：① **转轴方向角误差** $\arccos(|\hat{\boldsymbol{\omega}}^\top \boldsymbol{\omega}^*|)$（度 `°`）；② **转轴空间位置距离误差** $\|(\mathbf{I} - \boldsymbol{\omega}^*\boldsymbol{\omega}^{*\top})(\hat{\mathbf{p}}_{\mathrm{hinge}} - \mathbf{p}_{\mathrm{hinge}}^*)\|_2$（厘米 `cm`，已在 `Step 5.1` 完整实现并导出 URDF）。

### 2. 三条深化路线的标准消融表列法与审稿人高频追问
- **标准四行递进消融模板**（以高反光/弱纹理几何补全为例）：
  1. `Frozen Backbone Baseline`（全图与难材质子区域 `Trap-ROI RMSE` 分开单列汇报！）
  2. `+ Bilateral / Uniform Smoothing`（证明普通滤波虽然平滑了高光，但糊掉了真实物体深度边缘）
  3. `+ Specular/Low-Grad Uncertainty Mask Only`（证明只在失效区释放更新可保护正常纹理区）
  4. `+ Glare-Ignored Edge-Stopped Propagation (Full Ours)`（证明跨越虚假高光环边界传播邻域几何最关键）。
- **审稿人高频追问防御**：
  - **Q1**：“单目最小二乘对齐用了真值深度的全局缩放和平移 $(s, t)$，真实部署没真值怎么定尺度？” → **回答**：评测用 MiDaS 协议是为了剥离全局尺度歧义、纯粹衡量相对几何形状准确度；真实部署（如 `Step 7.1` 或接入 `Depth-Anything-V2-Metric` / 双目基线 / IMU）直接输出绝对米制尺度，本方法的几何修复与铰链反演在任意正尺度下均等变成立。
  - **Q2**：“Kabsch SVD 遇到背景点混入可动部件掩码时会被离群点拉偏怎么办？” → **回答**：真实视频存在手部遮挡与分割毛刺时，在外层套一个 **100 次随机三点采样的 3D RANSAC 循环**（耗时 `< 2 ms`）剔除离群点后再做全内点 SVD 精化，鲁棒性可立即应对 40%+ 离群噪声。
