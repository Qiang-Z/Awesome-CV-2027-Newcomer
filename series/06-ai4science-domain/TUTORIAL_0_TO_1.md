# 从 0 到 1 上手 AI4Science 与专业场景视觉：新手实战手册

配套代码：[`06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](./06_AI4Science_Domain_ZeroToOne_Lab.ipynb)  
依赖清单：[`requirements.txt`](./requirements.txt)  
返回本系列首页：[`README.md`](./README.md)

这份手册写给手头有**医学影像、智慧农林病虫害/表型、生态红外与遥感监测、显微病理或工业表面质检课题**的研究生与青年科研人员。

为什么说方向 06 是普通课题组性价比最高、最稳保毕业还能冲大奖的黄金赛道？  
1. **大厂抢不走的数据护城河**：通用多模态大模型吃遍了互联网图文，但没见过你课题组温室里的柑橘早期溃疡病斑、某三甲医院特定序列的罕见病灶切片、或产线高反光金属件的微米级划痕。
2. **顶会与一区顶刊“双栖红利”**：NeurIPS 2026 两篇最佳论文（`Targeted Review / ACORN` 与 `MoveBench`）同时花落生态视觉，证明纯正的科学视觉问题在顶级 AI 会议备受推崇；同时，同一套方法体系也是 `IEEE TMI / MedIA`（医学）、`COMPAG / Plant Phenomics`（智慧农业）、`RSE / ISPRS`（遥感）、`IEEE TII / TIM`（工业质检）等中科院一区 Top 期刊最欢迎的硬通货。

---

## 一、零门槛环境准备（三选一 · 100% 免审核公开权重）

配套 Notebook 默认采用 Apache-2.0 全公开免申请的 **`flaviagiammarino/medsam-vit-base`**（开源 `MedSAM` 官方权重移植版）与 **`facebook/dinov2-small`**，无需等待任何 Hugging Face 门控权限审批。

### 方案 A：Google Colab 免费版（零配置推荐）
1. 一键打开：  
   [在 Google Colab 中打开 `06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb)
2. 切换运行时类型为 **`T4 GPU`**（全程峰值显存仅约 **1.9 GB**）。
3. 依次运行 `Step 0` 至 `Step 7`，约 3 分钟出齐全部实验表与 300-DPI 论文三联图。

### 方案 B：国内算力云（AutoDL / 矩池云 / 实验室单卡）
```bash
git clone https://github.com/Qiang-Z/Awesome-CV-2027-Newcomer.git
cd Awesome-CV-2027-Newcomer/series/06-ai4science-domain
pip install -r requirements.txt
```
在 `Step 0.1` 中将 **`USE_HF_MIRROR = True`** 打开，即可通过国内镜像高速拉取 `MedSAM` 与 `DINOv2-Small`。

### 方案 C：本地电脑 Conda 环境
```bash
conda create -n ai4sci_cv python=3.11 -y && conda activate ai4sci_cv
pip install -r requirements.txt
jupyter lab 06_AI4Science_Domain_ZeroToOne_Lab.ipynb
```

---

## 二、三大王牌方法白话拆解（把最佳论文思想变成你的论文模块）

1. **为什么 `SAM / MedSAM` 一跨医院、一从实验室走到农田（Lab-to-Field）就会崩？（`Step 1–3`）**  
   两个致命原因同时发生：① 新医院 MRI 磁场偏置或大田阳光阴影造成**大尺度低频照明偏场（Bias Field）**，压扁了病灶与正常组织的局部对比度；② 上游自动检测器在新域给出的提示框发生偏移和缩放漂移，而 `SAM` 极度依赖框的紧致度。  
   **解法**：`Step 3.1` 先用同态低频包络除法剥离光照/磁场偏场，再围绕粗略框生成多组对称候选框，利用预测掩码边界的**香农熵（Shannon Entropy）度量不确定性**——越确信（低熵）的分割结果赋予越高融合权重，无需 1 张目标域标签即可大幅拉回 `Dice`！

2. **NeurIPS 2026 最佳论文 `ACORN` 到底发现了什么反常识规律？（`Step 4`）**  
   以前大家默认：“分类器准确率刷到 90%，直接数预测阳性的图片比例就能算出某病害的田间发病率或某物种的森林占有率”。  
   **大错特错！** 只要新监测点有 20%–30% 的枯叶/阴影诱发了系统性假阳性，哪怕总体准确率看着还行，算出来的宏观发病率也会从真实的 `18%` 虚高到 `30%+`！更坑的是，如果你按传统主动学习“专挑 0.5 附近最不确定的图让专家改标签，然后直接求平均”，因为抽样不是随机的，**依然是有偏估计**！  
   **`Mini-ACORN` 的精髓**：按残差不确定性信息增益 $q_i \propto \sqrt{\hat{p}_i(1-\hat{p}_i) + \sigma_{\mathrm{ood},i}^2}$ 分配抽检概率，并用 **Horvitz-Thompson / 广义差分重要性权重** $\frac{y_i - \hat{p}_i}{N \cdot q_i}$ 做无偏校正——仅需专家复核 10% 的高价值样本，统计误差直接砍掉八成以上！

3. **CVPR 2026 `MDAE` 的“空间掩码 + 扩散去噪”为什么比单纯 `MAE` 更懂专业影像？（`Step 5`）**  
   专业病理和农林病斑的难点是**“宏观分布形态 + 微米级内部纹理”缺一不可**（例如同心环斑 vs 弥散细颗粒斑）。纯掩码（`MAE`）只猜被遮住的大块轮廓，对可见块的细微纹理偷懒放过；纯去噪只修局部像素噪声，不学跨区域长程结构。在同一个时间条件编码器里**同时挖掉 40% 空间块 + 给剩下 60% 可见块加扩散噪声**，在只有 10-shot 标注时优势立竿见影。

---

## 三、Notebook 七步通关与读数指南

| 步骤 | 代码模块 | 跑完重点检查什么数字？ |
| :--- | :--- | :--- |
| **Step 0** | 环境与随机种子 | 确认 `outputs_ai4science_lab/` 与 `failure_cases/` 就绪。 |
| **Step 1** | 冻结 `MedSAM` 单样本诊断 | 对比 `Source Lab` 与 `Target Shifted` 同一病灶在偏场+框漂移下的分割坍塌。 |
| **Step 2** | 12 对标本跨域批量评测 | 查看 `Domain_Drop` 均值（通常暴跌 15~25 个点）及归档至 `failure_cases/` 的失灵样本。 |
| **Step 3** | 起步题 ①：免标签测试时校准 | 观察 `Calibrated_TTA_Dice (%)` 相比 `Naive_Target_Dice (%)` 的净回升幅度与边界熵热力图。 |
| **Step 4** | 起步题 ②：Mini-ACORN 复核 | 对比 `10%` 专家复核预算下 `Naive AI`、`Biased Margin`、`Random Unbiased` 与 `Mini-ACORN` 的 `RMSE ↓`。 |
| **Step 5** | 起步题 ③：Mini-MDAE 自监督 | 对比 `No SSL`、`Mask-Only`、`Denoise-Only` 与 `Dual Mask+Denoise` 的 `10-Shot Probe Acc (%) ↑`。 |
| **Step 6** | 汇总表 + 300-DPI 三联图 | 打开 `ai4science_domain_ablation.pdf` 矢量图（含分割柱状图、复核预算误差曲线与少样本探针图）。 |
| **Step 7** | 自定义数据与专家复核表导出 | 检查 `./my_custom_science_data/top20_expert_review_checklist.csv`，可直接发给领域专家打标！ |

---

## 四、如何把这套代码结合你的领域数据发顶会 / 一区顶刊？

1. **路线 1：Lab-to-Field（实验室到田间）/ 多中心医学分割的免源域测试时自适应（Source-Free TTA）**
   - **适用场景**：智慧农业（实验室离体叶片 → 田间复杂光照冠层病害分割）、多中心超声/MRI 肿瘤分割、工业跨机台缺陷分割。
   - **升级切口**：在 `Step 3` 基础上，利用低熵高置信度候选掩码在线微调 `MedSAM` 掩码解码器中的 LayerNorm 仿射参数（仅几千个参数，单张图或单批次更新），在真实跨中心医学集（如 `Prostate MRI / Polyp`）或田间农业病害集上刷出免标注新纪录。

2. **路线 2：人机协同无偏科学普查系统（AI + Targeted Expert Review）**
   - **适用场景**：大规模农林病虫害遥感/无人机发生率普查、红外相机生物多样性监测、医院大规模流行病筛查统计、半导体晶圆批次良率估计。
   - **升级切口**：直接把 `ACORN` 思想引入你的学科（目前农业、遥感测产与工业良率统计领域几乎还是空白蓝海！），把深度学习不确定性校准与统计学无偏抽样估计结合，既有扎实理论证明（无偏性与渐近方差界），又有极高行业应用价值。

3. **路线 3：面向 3D 体数据 / 高光谱 / 多时相遥感的掩码–扩散双目标自监督基座**
   - **适用场景**：拥有大量无标注 3D CT/MRI、无人机多光谱农田图像、显微细胞时间序列或工业无缺陷晶圆图，但精细标注极少。
   - **升级切口**：在课题组积攒的数万张无标注专业图像上用 `MDAE` 掩码+去噪双目标做领域持续预训练（Domain-Adaptive Continual SSL），随后在 5-shot / 10-shot 下游分级、分割和预后预测任务上全面碾压通用自然图像预训练权重。

---

## 五、代表论文官方仓库入口

```bash
# 1. ACORN / Targeted Review (NeurIPS 2026 Best Paper · 面向科学普查的靶向主动专家复核)
git clone https://github.com/timmh/acorn.git

# 2. Zoom-IQA (ECCV 2026 · 不确定性感知与区域放大推理图像质量评估)
git clone https://github.com/EthanLiang99/Zoom-IQA.git

# 3. MoveBench (NeurIPS 2026 E&D Best Paper · 全球野生动物迁徙预测 2.6M 定位基准)
git clone https://github.com/justinkay/movebench.git
```

---

## 六、新手常见报错急救表（FAQ）

1. **`SamProcessor` 传入 `input_boxes` 报维度错误？**：Hugging Face `SamProcessor` 要求单图单框也必须写成三维嵌套列表 `[[[x1, y1, x2, y2]]]`（分别对应 `[batch, num_boxes, coords]`），`Step 1.1` 已封装好标准接口。
2. **非正方形高分辨率真实图片（如 `1920×1080` 田间图）送入 `MedSAM` 后掩码坐标对不上？**：非正方形图在 `SAM` 内部会被长边缩放到 `1024` 并在短边补零；若输入非正方形原图，请使用 `medsam_processor.image_processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())`，或先按正方形 ROI 裁剪/缩放至 `512×512` 再分割。
3. **`Mini-ACORN` 抽样概率 $q_i$ 里为什么要加 `+ 0.03` 防护底数（Defensive Mixture）？**：统计学上 Horvitz-Thompson 除以 $q_i$ 时，若某个意外出错的样本 $q_i \to 0$，会导致权重 $1/q_i$ 爆炸、方差激增！混入 3%~5% 的均匀分布底数是重要性抽样保证有限方差的经典铁律。
4. **医学 16-bit DICOM / NIfTI 图像怎么喂给 `MedSAM`？**：先按器官对应的临床窗宽窗位（或 `0.5% ~ 99.5%` 分位数截断）线性归一化到 `[0, 255]` 并复制成三通道 RGB `uint8`，这是官方 `MedSAM` 预处理的标准规范。
5. **10-shot 线性探针过拟合怎么办？**：少样本探针务必对冻结编码特征先做 `F.normalize(..., dim=-1)` L2 归一化，并加上适度 `weight_decay=1e-2`（或直接使用余弦原型分类器 / Ridge 岭回归），切忌在 10-shot 上解冻整个主干硬训。
6. **如何同时兼顾 CV 顶会与行业一区顶刊的写作偏好？**：投 CV 顶会重点讲**算法通用性、不确定性理论推导与跨模态消融**；投行业一区顶刊（如 `COMPAG / TMI / RSE`）重点补充**真实采集场景细节、不同生长阶段/设备亚组分析、以及对下游农学/临床决策误差的实际改善（如 `Step 4` 的发病率无偏估计）**。

---

## 七、专业分割与无偏科学统计公式速查卡及审稿防御指南

### 1. 医学/农林分割与 `ACORN` 无偏估计标准数学公式
- **重叠度（Dice / IoU ↑）与 95% 豪斯多夫边界距离（HD95 ↓，`Step 1.1` 已完整实现）**：
  $$\mathrm{Dice}(P, G) = \frac{2|P \cap G|}{|P| + |G|}, \qquad \mathrm{IoU}(P, G) = \frac{|P \cap G|}{|P \cup G|}$$
  $$\mathrm{HD95}(\partial P, \partial G) = \mathrm{Percentile}_{95}\!\left(\left\{\min_{\mathbf{g}\in\partial G}\|\mathbf{p}-\mathbf{g}\|_2 : \mathbf{p}\in\partial P\right\} \cup \left\{\min_{\mathbf{p}\in\partial P}\|\mathbf{g}-\mathbf{p}\|_2 : \mathbf{g}\in\partial G\right\}\right)$$
  （切记：投 `IEEE TMI / MedIA / COMPAG` 时，`Dice` 与 `HD95` 一对互补指标缺一不可——`Dice` 看主体面积重叠，`HD95` 看病灶毛刺边界是否越界！）。
- **`ACORN` 风格广义差分重要性无偏估计量（Generalized Difference / Hansen-Hurwitz Estimator）**：
  设总普查样本数为 $N$，AI 原始预测分数为 $\hat{p}_i$，按靶向抽样概率分布 $\sum_{i=1}^N q_i = 1$（$q_i > 0$）有放回抽取 $m$ 个样本交由专家复核真实标签 $y_{i_k} \in \{0, 1\}$，则总体真实阳性率 $\theta^* = \frac{1}{N}\sum_{i=1}^N y_i$ 的严格无偏估计为：
  $$\hat{\theta}_{\mathrm{ACORN}} = \frac{1}{N}\sum_{i=1}^{N}\hat{p}_i + \frac{1}{m}\sum_{k=1}^{m}\frac{y_{i_k} - \hat{p}_{i_k}}{N \cdot q_{i_k}}, \qquad \mathbb{E}[\hat{\theta}_{\mathrm{ACORN}}] = \theta^*$$
  理论最优抽样分布满足 $q_i^* \propto \sqrt{\mathbb{E}[(Y_i - \hat{p}_i)^2]}$——即**预测越不确定、或跨域假阳性风险越高的站点，越值得分配专家复核概率**！

### 2. 标准递进消融表与审稿人高频追问防御
- **跨域专业分割标准四行消融表**：
  1. `Source-Pretrained MedSAM Direct Transfer`（汇报 `Dice ↑`, `IoU ↑`, `HD95 ↓`）
  2. `+ Homomorphic Bias-Field Normalization Only`（消除设备磁场/大田光照阴影偏场）
  3. `+ Uniform Multi-Jitter Box Averaging`（缓解检测框漂移，但未区分好框与坏框）
  4. `+ Shannon-Entropy Uncertainty-Weighted Fusion (Full Ours)`（低熵高确信掩码主导融合，边界 `HD95` 显著下降）。
- **审稿人高频追问防御**：
  - **Q1**：“低香农熵一定代表分割正确吗？如果模型在错误伪影上过度自信（Overconfident Low Entropy）怎么办？” → **回答**：这就是为什么必须先做第 1 步同态低频偏场消除 + 围绕检测框对称约束采样范围！同时在论文讨论部分可进一步结合 **候选框之间的两两预测一致性（Pairwise IoU Consensus Weighting）** 与单框熵联合加权，彻底杜绝孤立伪影框过度自信。
  - **Q2**：“在临床或农田做 10-shot 实验，不同抽到的 10 张图方差很大，结果可信吗？” → **回答**：所有 5-shot / 10-shot 专业视觉实验严禁只跑 1 次划分！必须用 **5 个不同随机种子独立抽样 5 组支撑集（Support Splits），汇报 `Mean ± Std` 并做配对 Wilcoxon 符号秩检验（$p < 0.05$）**，这是医学与农林一区顶刊审稿的黄金标准。
