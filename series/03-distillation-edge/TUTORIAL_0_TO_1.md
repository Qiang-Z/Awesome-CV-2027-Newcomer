# 从 0 到 1 上手能力蒸馏与端侧小模型：新手实战手册

配套代码：[`03_Distillation_Edge_ZeroToOne_Lab.ipynb`](./03_Distillation_Edge_ZeroToOne_Lab.ipynb)  
依赖清单：[`requirements.txt`](./requirements.txt)  
返回本系列首页：[`README.md`](./README.md)

这份手册专门写给**算力只有 1 张消费级 GPU、但想做高性价比顶会/顶刊课题的新手**。CVPR 2026 的 `DrivePI`（0.5B 反超 7B）、`GenieDrive`（3.47M 参数跑 41 FPS）、`Fast-ThinkAct`（延迟降低 89.3%）以及 `ChordEdit`（一步低能量传输）共同验证了一个事实：**通用大模型在具体垂直任务上高达九成的参数与推理步数都是冗余的**。

按顺序跑完配套 Notebook，你将在 3 分钟内掌握 **“借大训小特征蒸馏”、“免训练动态视觉 Token 剪枝”与“多步慢推理向单步隐空间压缩”** 三套完整代码原型，并导出一份可直接部署到树莓派/工控机 CPU 的小于 2MB 端侧权重。

---

## 一、零门槛环境准备（三选一）

### 方案 A：Google Colab 免费版
1. 一键打开：  
   [在 Google Colab 中打开 `03_Distillation_Edge_ZeroToOne_Lab.ipynb`](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb)
2. 切换运行时类型为 **`T4 GPU`**（全程峰值显存仅约 **1.6 GB**）。
3. 依次运行 `Step 0` 至 `Step 7`。

### 方案 B：国内算力云（AutoDL / 矩池云 / 校园网单卡）
```bash
git clone https://github.com/Qiang-Z/Awesome-CV-2027-Newcomer.git
cd Awesome-CV-2027-Newcomer/series/03-distillation-edge
pip install -r requirements.txt
```
在 `Step 0.1` 中勾选 **`USE_HF_MIRROR = True`**，即可自动通过国内镜像高速拉取 `facebook/dinov2-base` 教师基座与 `beans` 真实植物病害细粒度数据集（若离线环境无外网，代码已内置自动生成细粒度表面缺陷数据兜底，永不断流）。

### 方案 C：本地电脑 Conda 环境
```bash
conda create -n edge_kd python=3.11 -y && conda activate edge_kd
pip install -r requirements.txt
jupyter lab 03_Distillation_Edge_ZeroToOne_Lab.ipynb
```

---

## 二、核心概念白话拆解（跑代码前先搞懂这 4 件事）

1. **为什么少样本下“从头硬训小模型（Train from Scratch）”一定会翻车？**  
   只有几百张专业图片（如罕见叶片病害、工业微裂纹）时，`0.28M` 参数的小卷积网络根本分不清“病斑纹理”和“背景泥土光照”，极易死记硬背训练集噪声（你在 `Step 2` 会亲眼看到它的验证集准确率显著低于教师）。

2. **为什么“特征对齐 + 软标签蒸馏”能让同一个小模型脱胎换骨？**  
   `DINOv2-Base` 看过上亿张图，它的 768 维隐特征天然把“物体语义结构”和“背景杂波”分开了。我们在训练期给小网络挂一个临时的线性投影头 `proj_to_teacher`（`Step 3`），强迫小网络学出与教师方向一致的特征表示；**训练结束部署时把这个投影头直接扔掉**——小模型不增加哪怕 1 个推理参数，却继承了大模型的抗干扰表征！

3. **什么叫“免训练动态视觉 Token 剪枝”？**  
   ViT 把图片切成 256 个小方块（Patch Tokens），其中 60%–70% 是毫无信息量的背景。`Step 4` 展示了如何在第 4 层读取 `[CLS]` 对各图像块的注意力显著性，直接扔掉后 65% 的背景块——**不改一个权重参数，后 8 层计算量立减三分之二**。

4. **什么叫“多步慢推理向一步隐规划压缩”？**  
   `Fast-ThinkAct` 之所以能把 VLA 延迟砍掉 89.3%，是因为它不再让模型逐字吐出几百个词的文字思维链，而是把长推理蒸馏成几个紧凑隐空间向量；`ChordEdit` 则用低能量最优传输把多步迭代拉直成一步跳变。`Step 5` 用极简代码复现了这一“$K=16$ 步慢迭代 → $1$ 步低能量隐空间直达”的核心思想。

---

## 三、Notebook 七步通关与读数指南

| 步骤 | 代码模块 | 重点观察什么数字？ |
| :--- | :--- | :--- |
| **Step 0** | 环境初始化 | 确认 GPU 就绪并生成 `outputs_distill_lab/`。 |
| **Step 1** | 冻结 `DINOv2-Base` 教师 | 记录教师的 `Accuracy`（上限参考）以及 `86.6M` 参数带来的延迟与显存成本。 |
| **Step 2** | `0.28M` 小模型从头硬训 | 观察没有教师引导时的精度跌落，查看 `failure_cases/` 中被误判的细粒度样本。 |
| **Step 3** | 起步题 ①：特征+软标签蒸馏 | 对比 `1_TinyStudent_从头硬训` 与 `2_TinyStudent_特征+软标签蒸馏`：完全相同的 `0.28M` 参数与极高 FPS，准确率回升了多少个点？ |
| **Step 4** | 起步题 ②：动态 Token 剪枝 | 拖动 `KEEP_TOKEN_RATIO`（如 `0.25 / 0.35 / 0.50`），观察保留 35% Token 时 `FPS` 提升幅度与精度损失有多小。 |
| **Step 5** | 起步题 ③：一步隐空间压缩 | 查看 `16-Step` 与 `1-Step` 的耗时降幅百分比（通常 >85%）及终点特征余弦相似度（通常 >0.99）。 |
| **Step 6** | 帕累托前沿图（Pareto Plot） | 打开 `edge_pareto_frontier.pdf`：左上角是“又快又准又小”的黄金区域，这是所有端侧轻量化论文的灵魂配图。 |
| **Step 7** | 导出 TorchScript + 纯 CPU 实测 | 查看导出的 `tiny_edge_student_scripted.pt` 文件大小（仅约 **1.2 MB**）以及纯 CPU 单线程下的实时 FPS。 |

---

## 四、如何从这份练习代码深化成独立小论文？

1. **路线 1：面向密集预测（分割 / 检测 / 姿态）的跨架构关系蒸馏**
   - **升级切口**：`Step 3` 对齐的是全局 `CLS` 向量；做分割或小目标检测时，把 `DINOv2/v3` 或 `SAM 3` 的 **局部 Patch-to-Patch 亲和度矩阵（Relation Affinity Matrix）** 与边界高频梯度一起蒸馏进 `1M–3M` 的轻量 CNN/MobileViT 学生网络，专攻无人机巡检、农田病虫害或工业表面缺陷分割。

2. **路线 2：预算感知的自适应 Token 合并（Budget-Aware Token Merging）**
   - **升级切口**：直接丢弃背景 Token（Hard Pruning）在分割或计数任务里可能漏掉边缘小目标。改成 **背景相似块聚类合并 + 前景高显著块原分辨率保留**，并让保留比例根据每张图的视觉复杂度自适应调节。

3. **路线 3：端侧多模态小模型的隐空间思维链蒸馏**
   - **升级切口**：参考 `DrivePI`（0.5B）与 `Fast-ThinkAct`，用 `Qwen3-VL-8B` 在你的专业任务上生成带推理过程的高质量伪标签，把中间视觉关注区域与推理隐状态一起蒸馏进 `0.5B–2B` 端侧模型，在保持单步低延迟的同时反超大模型的零样本表现。

---

## 五、代表论文官方仓库全量复现入口

```bash
# 1. DrivePI (CVPR 2026 · 0.5B 空间感知 4D 自动驾驶统一模型)
git clone https://github.com/happinesslz/DrivePI.git

# 2. GenieDrive (CVPR 2026 · 3.47M 参数 41 FPS 物理感知驾驶世界模型)
git clone https://github.com/Huster-YZY/GenieDrive.git

# 3. ChordEdit (CVPR 2026 Best Student HM · 免训练一步低能量传输图像编辑)
git clone https://github.com/ChordEdit/ChordEdit.git
```

---

## 六、新手常见报错急救表（FAQ）

1. **`Step 4` 读取 `attn_probs` 为 `None`**：新版 `transformers` 默认开启 `sdpa` 加速注意力，不返回权重矩阵；`Step 1.1` 加载模型时已显式指定 `attn_implementation="eager"`，移植代码时切勿删掉该参数。
2. **蒸馏时总 Loss 震荡不收敛**：检查 `KD_TEMP` 温度系数后是否乘了 `KD_TEMP ** 2`（因为软化后的梯度幅值会缩小 $1/T^2$，乘回 $T^2$ 才能与交叉熵梯度量级平衡，`Step 3.1` 已为你配平）。
3. **小模型参数量怎么算才符合审稿规范？**：训练期挂的 `proj_to_teacher` 在推理前必须剥离（如 `Step 7.1` 的 `DeployableEdgeWrapper`），论文表格中汇报实际推理图的参数量与 FLOPs，并在正文注明辅助蒸馏头仅在训练期存在。
4. **导出 TorchScript 时报设备不一致错误**：先 `.cpu().eval()` 把模型和 `dummy_input` 统一放到同一设备再 `torch.jit.trace`。
5. **想换成自己的分类数据集**：按 `my_custom_dataset/class_A/*.jpg`、`class_B/*.jpg` 放好，用 `torchvision.datasets.ImageFolder` 替换 `Step 1.1` 的列表即可直接跑通全套蒸馏与帕累托出图。
6. **CPU 测速波动大**：测延迟前务必先跑 5–10 次预热（Warm-up），再对 50–100 次推理取均值（`Step 7.1` 已按标准测速规范编写）。

---

## 七、蒸馏与端侧轻量化核心公式速查卡及审稿防御指南

### 1. 混合知识蒸馏与效率核算标准公式
- **特征对齐 + 温度软标签混合蒸馏总损失（`Step 3.1` 精确实现）**：
  $$\mathcal{L}_{\mathrm{total}} = (1 - \lambda_{\mathrm{KL}})\,\mathcal{L}_{\mathrm{CE}}(\mathbf{z}_S, y) + \lambda_{\mathrm{KL}}\,T^2\,\mathrm{KL}\!\left(\sigma\!\left(\frac{\mathbf{z}_T}{T}\right)\,\Big\|\,\sigma\!\left(\frac{\mathbf{z}_S}{T}\right)\right) + \lambda_{\mathrm{feat}}\!\left(1 - \frac{\langle P(\mathbf{h}_S), \mathbf{h}_T\rangle}{\|P(\mathbf{h}_S)\|_2\,\|\mathbf{h}_T\|_2}\right)$$
  其中 $T$ 为蒸馏温度（常用 $2 \sim 4$），乘以 $T^2$ 是为了补偿 Softmax 除以 $T$ 后梯度幅值缩小 $1/T^2$ 的尺度衰减；投影头 $P(\cdot)$ 仅在训练期存在，部署前通过 `DeployableEdgeWrapper` 彻底剥离，推理额外参数开销严格为 **0**。
- **ViT 动态 Token 剪枝理论计算量节省比**：设总层数为 $L$，在第 $l_p$ 层后仅保留比例 $r \in (0, 1]$ 的图像块，由于 FFN 复杂度为 $O(N)$、自注意力为 $O(N^2)$，剩余 $(L - l_p)$ 层计算量近似缩减至原来的 $r \sim r^2$ 倍（例如 $L=12, l_p=4, r=0.35$ 时，后 8 层算力减少约 **65%–85%**）。

### 2. 标准四行递进消融表与审稿高频追问
- **端侧蒸馏标准消融表**：
  1. `TinyStudent (0.28M) Train from Scratch`（基线）
  2. `+ Soft-Logits KL Distillation Only`（验证类别暗知识增益）
  3. `+ Cosine Feature Alignment Only`（验证大模型抗背景干扰表征迁移增益）
  4. `+ Hybrid Feature + Soft-Logits KD (Full Ours)`（完整方法，附 `Deploy Params / FLOPs / GPU & CPU FPS`）。
- **审稿人高频追问防御**：
  - **Q1**：“为什么选 `0.28M` 自建小网络，不和 `MobileNetV3-Small / ShuffleNetV2` 在相同 FLOPs 下比？” → **回答**：正式写论文主表时，把 `TinyEdgeStudent`、`MobileNetV3-Small`、`EdgeNeXt-XXS` 都放进同一套蒸馏框架各训一版，证明你的蒸馏机制对不同轻量骨干均能稳定涨点，说服力直接拉满！
  - **Q2**：“FLOPs 降了但 GPU 上 `Batch=1` 实际 FPS 提升没达到理论倍数怎么办？” → **回答**：小模型在高端 GPU 上跑 `Batch=1` 往往受限于核函数启动开销（Memory/Launch-bound 而非 Compute-bound）。务必像 `Step 7.1` 一样**同步汇报纯 CPU 单线程延迟（或树莓派 / Jetson Orin Nano / ONNX Runtime 端侧实测延迟）**，在真实边缘硬件上算力削减会 1:1 转化为实打实的帧率跃升。
