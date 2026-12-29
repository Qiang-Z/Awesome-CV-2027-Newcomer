# 新手从 0 到 1 第一篇视觉论文实战指南 (Beginner Research Playbook)

[返回主目录](./README.md) | [English Overview](./README_EN.md)

这份手册专门补齐**“跑通了入门代码之后，怎么选准适合自己条件的题目、去哪下公开标准测试集、论文里的四张核心表格怎么设计、以及怎么避开审稿人一眼拒稿的低级硬伤”**这四个最实际的问题。

---

## 一、三分钟对号入座：按你的真实条件选定主攻方向

不要贪多同时开两条线。请对照你目前的**硬件显存、组内数据积累、个人强项与毕业/投稿时间要求**，从下表直接锁定 1 个主攻方向与对应的起步 Notebook：

| 你的实际情况与诉求 | 首选方向 | 次选方向 | 推荐起步切口（对应 Notebook 关卡） | 典型投稿出口 |
| :--- | :--- | :--- | :--- | :--- |
| **只有 1 张 12G–16G 卡（甚至借用 Colab T4），组里没有任何私有数据，想最快在 2–3 个月内验证想法** | **[01 · VLM 盲区与测试时增强](./series/01-vlm-blind-spots/)** | **[03 · 能力蒸馏与端侧小模型](./series/03-distillation-edge/)** | 免训练空间裁剪计数（NB01 Step 3）、动态门控视觉对比解码（NB01 Step 4）、免训练 ViT Token 剪枝（NB03 Step 4） | CVPR / ICCV / ECCV / ICLR / AAAI / TMM |
| **手头有导师项目的垂直行业数据（农田病虫害/果实、医学 CT/MRI/超声、遥感生态、工业表面缺陷）** | **[06 · AI4Science 与专业场景视觉](./series/06-ai4science-domain/)** | **[03 · 能力蒸馏与端侧小模型](./series/03-distillation-edge/)** | 免标签跨设备/跨田间测试时校准（NB06 Step 3）、靶向专家复核无偏统计（NB06 Step 4）、把大模型蒸馏进 `<1M` 边缘巡检网络（NB03 Step 3） | **顶会 + 一区顶刊双栖**：CVPR / NeurIPS + `TMI / MedIA / COMPAG / RSE / TII` |
| **微积分、线性代数与大学物理功底扎实，不想拼调参炼丹，想靠干净的数学/光学公式拿高分** | **[04 · 物理光学与非 RGB 感知](./series/04-physics-non-rgb/)** | **[02 · 3D/4D 重建与几何表示](./series/02-3d-4d-geometry/)** | 可微斯托克斯–菲涅尔偏振测试时法线引导（NB04 Step 3）、高光/弱纹理变分几何修复（NB02 Step 3）、刚体/关节 SVD 运动学反演（NB02 Step 5） | CVPR / ICCV / ECCV / TPAMI / TIP / ICCP |
| **想切入机器人/具身智能/AR 眼镜热门赛道找工作或读博，但实验室没有几十万的双臂/人形真机** | **[05 · 第一视角与轻量具身](./series/05-egocentric-embodied/)** | **[02 · 3D/4D 重建与几何表示](./series/02-3d-4d-geometry/)** | 第一视角手掌重度遮挡下的流式功能区追踪（NB05 Step 3）、VLA 动作感知 Token 剪枝与动作分块加速（NB05 Step 4）、日常交互视频关节重建（NB02 Step 5） | CVPR / CoRL / ICRA / IROS / RA-L |
| **做工程落地或嵌入式边缘部署（无人机机载芯片、树莓派、Jetson、产线高帧率工控机）** | **[03 · 能力蒸馏与端侧小模型](./series/03-distillation-edge/)** | **[04 · 物理光学与非 RGB 感知](./series/04-physics-non-rgb/)** | 冻结 `DINOv2` 向 `<0.5M` 深度可分离网络做特征+软标签混合蒸馏（NB03 Step 3）、事件相机高速防抖轻量特征对齐（NB04 Step 4） | TCSVT / TII / TIM / Edge AI 专题 / ECCV |

---

## 二、六大方向「免申请基座 + 公开标准数据集 + 必测指标」全景速查表

在配套 Notebook 中用内置轻量数据把你的方法调通（证明有效）之后，正式写论文只需接入下表列出的**社区公认公开基准数据集（均无需自购硬件）**即可出正式大表：

| 方向 | 默认免申请开源基座 (Hugging Face ID) | Colab T4 显存峰值 | 论文正式实验推荐公开数据集（磁盘规模） | 审稿人必看的核心精度指标与效率指标 |
| :--- | :--- | :---: | :--- | :--- |
| **01 · VLM 盲区** | `Qwen/Qwen3-VL-2B-Instruct`<br>`IDEA-Research/grounding-dino-tiny` | ~5.5 GB | `VLMBias` (`anvo25/vlms-are-biased`, ~1.5 GB)<br>`POPE` / `HallusionBench` (~1 GB)<br>`MMVP`（视觉盲区配对集, ~300 MB）<br>`CountBench` / `FSC-147` (~2 GB) | `Accuracy (%) ↑`、`Bias Rate (%) ↓`（反事实背答案率）、`Yes-Ratio Deviation ↓`、`Latency (ms/img) ↓`、`Token Cost ↓` |
| **02 · 3D/4D 几何** | `depth-anything/Depth-Anything-V2-Small-hf`<br>进阶：`naver/dust3r` / `facebook/vggt` | ~1.2 GB | `NYUv2` 测试集（室内 RGB-D 654 张, ~1.5 GB）<br>`ETH3D` / `7-Scenes`（多视角重建, ~3–5 GB）<br>`PartNet-Mobility` / `OPDMulti`（可动关节物体, ~4 GB） | 深度：`AbsRel ↓`、`RMSE (m) ↓`、`δ < 1.25 (%) ↑`<br>点云/表面：`Chamfer Distance ↓`、`F-Score ↑`<br>关节：`Axis Angle Err (°) ↓`、`Part mIoU ↑`、`FPS ↑` |
| **03 · 蒸馏与端侧** | 教师：`facebook/dinov2-base` (86.6M)<br>学生：`TinyEdgeStudent` (0.28M) | ~1.6 GB | 细粒度分类：`Beans` / `PlantVillage` / `CUB-200` / `Oxford-Pets` (0.1–2 GB)<br>密集预测：`Cityscapes` / `ADE20K` / `MVTec-AD` (~3–10 GB) | `Top-1 Acc (%) ↑` 或 `mIoU (%) ↑`、`Params (M) ↓`、`FLOPs / MACs (G) ↓`、`Peak VRAM (MB) ↓`、GPU & CPU `FPS ↑` |
| **04 · 物理与非 RGB** | `depth-anything/Depth-Anything-V2-Small-hf`<br>`facebook/dinov2-small` | ~1.4 GB | 偏振法线：`DiLiGenT-Pi` / `DeepSfP` / `PISR` / `NeRSP` (~2–8 GB)<br>事件相机：`DSEC` / `MVSEC` / `ECD` (~5–15 GB)<br>红外/可见光：`LLVIP` / `M3FD` (~4 GB) | 法线：`MAE (°) ↓`、`Median (°) ↓`、`% < 11.25° ↑`、`% < 22.5° ↑`<br>匹配：`MMA@1/2/3px (%) ↑`、`Homography AUC ↑`<br>去眩光：`PSNR / SSIM ↑` + 下游 `mIoU ↑` |
| **05 · 第一视角与具身** | `facebook/dinov2-small`<br>进阶：`HuggingFace LeRobot` | ~1.3 GB | 第一视角手物：`HOI4D` 子集 / `EPIC-KITCHENS-100` 裁剪帧 / `OakInk2` (~5–15 GB)<br>轻量闭环仿真：`LeRobot PushT` / `ALOHA Sim` / `LIBERO` (~2–6 GB) | 功能区/关键点：`Mean L2 (px) ↓`、`PCK@α (%) ↑`、`SIM / KLD`<br>闭环策略：`Success Rate (%) ↑`、`Control Freq (Hz) ↑`、`Sim-to-Real Drop (%) ↓` |
| **06 · AI4Science** | `flaviagiammarino/medsam-vit-base`<br>`facebook/dinov2-small` | ~1.9 GB | 医学跨中心：`ISIC` 皮肤镜 / `Kvasir-SEG` 息肉 / `ACDC` 心脏 MRI (~1–4 GB)<br>农林与生态：`PlantDoc`（田间病害） / `iWildCam`（红外动物普查） | 分割：`Dice (%) ↑`、`IoU (%) ↑`、`HD95 (px) ↓`<br>科学普查：`Parameter RMSE ↓`、`Empirical Bias`、`95% CI Coverage`<br>少样本：`5/10-Shot Acc (%) ↑` |

---

## 三、每一篇合格顶会 / 一区 SCI 论文必备的「四张标准实验表」

很多新手做完代码不知道论文实验章节怎么组织。无论你选上面哪个方向，只要把下面 **4 组图表** 做扎实，实验说服力就超过了 80% 的初投稿件：

### 1. 主对比表（Main Comparison Table）
- **核心作用**：证明你的方法在公开基准（以及你的目标退化/跨域场景）上优于现有代表性基线。
- **单卡公平对比技巧**：不要去和千卡重训的闭源巨无霸拼绝对总分，而要固定**完全相同的冻结开源基座**（例如统一基于 `Qwen3-VL-2B` 或统一基于 `Depth-Anything-V2-Small` / `MedSAM`），对比：
  - `Frozen Baseline`（原模型直接测）
  - `Naive Heuristic`（如改提示词、双线性平滑、随机抽检）
  - `2–3 个近年同设定开源竞争方法`
  - `Ours`（标出相对基线的净增益 `Δ` 与额外耗时/参数列）。

### 2. 单变量递进消融表（Step-by-Step Ablation Table）
- **铁律**：每一行**只增加或替换 1 个子设计**，并且每一行解决的问题都能在正文可视化图里找到对应的失效案例！
- **标准四行结构示例**（以方向 06 免标签跨域校准为例）：
  - Row 1: `MedSAM Direct Transfer`（目标域基线：`Dice = 72.4%`）
  - Row 2: `+ Homomorphic Bias-Field Correction`（消除低频阴影偏场：`Dice = 79.8%`）
  - Row 3: `+ Uniform Multi-Box Prompt Averaging`（解决框偏移，但好框坏框平均混合：`Dice = 83.1%`）
  - Row 4: `+ Shannon-Entropy Uncertainty Weighting (Full Ours)`（压低高熵模糊框权重：`Dice = 86.9%`）。

### 3. 效率账与帕累托权衡表（Efficiency & Pareto Accounting）
- **必记五项指标**：`可训练参数量 (Trainable Params)`、`总推理参数量 (Deploy Params)`、`峰值显存 (Peak VRAM MB/GB)`、`单样本延迟 (Latency ms)`、`吞吐帧率 (FPS / Control Hz)`。
- **加分操作**：所有配套 Notebook 的 `Step 6` 都已经自动为你统计了这些列——第一天跑实验就留存 CSV，写论文时无需返工。

### 4. 超参数敏感性与失效边界分析（Hyperparameter Sensitivity & Limitation Audit）
- **审稿人最爱看**：把你方法里的 1–2 个核心超参（例如 VCD 的对比强度 $\alpha \in [0, 1.5]$、Token 剪枝保留率 $r \in [0.15, 1.0]$、偏振引导步数 $T \in [10, 100]$、专家复核预算 $B \in [3\%, 25\%]$）拉出 5 个点画一条折线图，证明你的方法在较宽区间内都稳定优于基线，而不是靠抠某一个脆弱魔法数字碰巧涨点。
- **坦诚放 2 张失败案例（Limitation）**：在论文倒数第二段主动展示极端情况下（例如目标完全超出视野或信噪比归零）依然会失败的 2 张图并分析物理原因——审稿人不仅不会因此拒稿，反而会高度认可你的科研品味与严谨度。

---

## 四、投稿前必查的 8 条「防拒稿硬伤自检清单」

在把论文发给导师或提交 OpenReview / 期刊系统前，逐条打勾核对：

- [ ] **1. 评测期严禁随机采样导致不可复现**：多模态生成务必设 `do_sample=False`（贪心解码）；涉及随机抽样、少样本划分（10-shot）或数据增强训练的实验，务必固定种子并汇报 **3–5 个不同随机种子的 `均值 ± 标准差 (Mean ± Std)`**。
- [ ] **2. 测试时增强（TTA / VCD / 多框集成）绝不隐瞒推理耗时**：如果推理跑了 2 次前向传播，诚实汇报 `1.8×–2.0×` 延迟，并通过“不确定性门控动态触发”（只对 20% 难样本触发重审）把平均延迟压下来，这本身就是极好的创新点！
- [ ] **3. 蒸馏模型参数量严禁混淆“训练图”与“推理图”**：训练期的特征对齐投影头（如 `proj_to_teacher`）在部署前必须物理剥离（见 `NB03 Step 7.1`），并在表格脚注写明推理参数量不含训练辅助分支。
- [ ] **4. 单目几何评测必须写清尺度对齐协议**：单目相对深度/法线评测必须明确说明采用 `Least-Squares Scale-Shift Alignment in Disparity Space`（MiDaS 协议）还是 `Median Scaling`，严禁把未对齐的相对视差直接拿去减米制真值深度。
- [ ] **5. 物理光学加减法必须在线性辐射空间进行**：真实相机拍的 JPG 图经过了非线性 sRGB Gamma 变换（$\approx I^{1/2.2}$）；做斯托克斯偏振解算或光度立体前，若使用 8-bit sRGB 图需先反 Gamma 线性化，或直接使用 12/16-bit 线性 RAW 图。
- [ ] **6. 主动学习 / 人工抽检统计严禁“有偏挑图后直接算平均”**：只要不是均匀随机抽样，下游估计总体发病率/占有率/良率时就必须乘上逆抽样概率重要性权重（Horvitz-Thompson / 广义差分估计，见 `NB06 Step 4.1`），否则数学上是有偏估计。
- [ ] **7. GPU 测速必须包含 Warm-up 预热与 `torch.cuda.synchronize()`**：PyTorch CUDA 核函数是异步发射的，不加 `synchronize()` 测出来的耗时全是假的 CPU 发射时间；且前 5 次推理包含 cuDNN 算法搜索开销，必须跳过预热后再计时。
- [ ] **8. 论文配图全部导出矢量 PDF（字体内嵌）或 ≥300 DPI PNG**：杜绝截图发虚、红绿刺眼配色与遮挡图例；统一使用本仓库 `Step 6` 配置的去顶框/右框（Despined）、虚线网格与高对比印刷级灰黑红配色。
