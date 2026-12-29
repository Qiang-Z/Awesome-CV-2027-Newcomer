# 从 0 到 1 上手多模态大模型盲区与测试时增强：新手实战手册

配套代码：[`01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`](./01_VLM_BlindSpots_ZeroToOne_Lab.ipynb)  
依赖清单：[`requirements.txt`](./requirements.txt)  
返回本系列首页：[`README.md`](./README.md)

这份文档写给**第一次跑多模态大模型（VLM）实验的同学**。不需要千卡服务器，也不需要从头预训练任何模型——只要按顺序走完下面的步骤，你就能在半天之内把 ICLR 2026《Vision Language Models are Biased》与 CVPR 2026《Perceval》的核心现象和三种免训练改进原型亲手跑出来，并学会换成你自己的课题组数据。

---

## 一、零门槛环境准备（三选一）

### 方案 A：Google Colab 免费版（最推荐纯新手，免装驱动）
1. 直接点击一键链接打开 Notebook：  
   [在 Google Colab 中打开 `01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb)
2. 顶部菜单栏点击 **`代码执行程序 (Runtime)` → `更改运行时类型 (Change runtime type)`**。
3. 在硬件加速器中选择 **`T4 GPU`**（免费版 15GB 显存，跑本教程默认的 `Qwen3-VL-2B` 仅需约 4.5GB 显存），点击保存。
4. 在 `Step 0.1` 单元格中保持 `USE_HF_MIRROR = False`，按顺序从上往下点击每个代码块左侧的播放键即可。

### 方案 B：国内算力云（AutoDL / 矩池云 / 实验室校园网单卡）
1. 租用任意一张显存 ≥ 12GB 的显卡（例如 RTX 3060 12G / RTX 4060Ti 16G / RTX 3090 24G），基础镜像选 **PyTorch 2.4+ / Python 3.10–3.12 / CUDA 12.1+**。
2. 打开 JupyterLab 终端，拉取本仓库并安装依赖：
   ```bash
   git clone https://github.com/Qiang-Z/Awesome-CV-2027-Newcomer.git
   cd Awesome-CV-2027-Newcomer/series/01-vlm-blind-spots
   pip install -r requirements.txt
   ```
3. 在左侧文件树双击打开 `01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`。
4. **关键一步**：国内服务器直连 Hugging Face 往往较慢，请在 `Step 0.1` 勾选 **`USE_HF_MIRROR = True`**（并把 `INSTALL_PACKAGES` 设为 `False`，因为刚用 `requirements.txt` 装过了），代码会自动走国内 `hf-mirror.com` 高速下载权重与数据集。

### 方案 C：本地电脑（带 NVIDIA 独立显卡，显存 ≥ 8GB）
```bash
conda create -n vlm_lab python=3.11 -y
conda activate vlm_lab
# 先按你本地 CUDA 版本装好 PyTorch（以 CUDA 12.4 为例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# 再安装本实验其余依赖并启动 Jupyter
pip install -r requirements.txt
jupyter lab 01_VLM_BlindSpots_ZeroToOne_Lab.ipynb
```
> 若本地显卡只有 8GB 显存，把 `Step 1.1` 中的 **`LOAD_IN_4BIT = True`** 勾上（需额外 `pip install bitsandbytes`），显存占用会进一步压到 3GB 左右。

---

## 二、核心概念白话拆解（跑代码前花 3 分钟看懂）

新手看多模态论文最容易被术语绕晕，其实本实验只围绕 **4 个最朴素的概念**：

1. **反事实样本（Counterfactual Image）**  
   互联网上所有的狗都是 4 条腿、阿迪达斯球鞋都是 3 道杠、国际象棋开局都是 32 颗子。作者把图改成 **5 条腿的狗、4 道杠的鞋、31 颗子的棋盘**，这就叫“反事实样本”——专门用来检验模型到底是在**用眼睛数图**，还是在**用脑子背常识**。

2. **为什么要同时算 Accuracy（准确率）和 Bias Rate（背答案率）？**  
   - `Accuracy`：答对真实答案（如 `{5}`）的比例，越高越好。
   - `Bias Rate`：答出常识记忆值（如 `{4}`）的比例，越低越好。
   - **科研诊断意义**：如果模型只是视力模糊乱猜，它可能猜 3、4、6、7；但如果错题里绝大部分都精准落在 `{4}` 上（`Bias Rate` 很高），就证明**病根是语言先验覆盖了视觉信号**。

3. **为什么“改提示词（Prompt Engineering）”几乎没用？**  
   很多初学者的第一反应是写一句更严厉的提示词，比如 *“不要依赖常识，只看图片回答”*。你在 `Step 2` 亲手跑完就会看到，这种提示词往往只能带来 1–2 个点的微弱波动（甚至不涨），因为整张图的背景上下文（狗头、草地、球场）已经把语言模型的注意力锁死在常识分布上了。

4. **不重训大模型，单卡怎么破局？（测试时增强的三条路）**  
   既然不改模型权重，我们能动的只有三个地方——正好对应 Notebook 里的 `Step 3 / 4 / 5`：
   - **动输入（Step 3 · 空间裁剪）**：先用轻量开放词汇检测器把待数部位抠出来放大，切断背景上下文触发器；
   - **动解码（Step 4 · 视觉对比解码 VCD）**：同一张图做强模糊得到“纯常识先验分布”，在生成每个词时从清晰图 `logits` 里减掉模糊图 `logits`；
   - **动推理闭环（Step 5 · 声明级自检）**：参考 `Perceval`，先让模型答一版，再用外部检测器核查它说的数字对不对，冲突时把局部放大证据喂回去重答。

---

## 三、Notebook 七步通关与读数指南

建议按 **“半天跑通 → 两天改参数 → 一周换自己数据”** 的节奏推进：

| 步骤 | 代码模块 | 你跑完后重点观察什么？ |
| :--- | :--- | :--- |
| **Step 0** | 环境与随机种子 | 终端打印出 `cuda` 与显卡型号，确认创建了 `./outputs_vlm_lab/` 目录。 |
| **Step 1** | 单图对照（原图 vs 改图） | 观察同一模型在原图上能否轻松答对，而在改图上是否直接输出了 `expected_bias`。 |
| **Step 2** | 标准子集评测 + 错例归档 | 对比 `1_CF_Baseline` 与 `2_CF_DebiasedPrompt` 的两列数字；打开 `outputs_vlm_lab/failure_cases/` 肉眼看 10 张错图，体会什么叫“按失效原因归档”。 |
| **Step 3** | 起步题 ①：抠图再计数 | 对比 `3a_Oracle_RemoveBG`（官方干净去背景，代表这一思路的上限）与 `3b_AutoCrop_GroundingDINO`（你自己的全自动管线）。思考：为什么有些图自动裁剪后救回来了，有些图框偏了？ |
| **Step 4** | 起步题 ②：VCD 对比解码 | 拖动 `VCD_ALPHA`（例如试 `0.5`、`0.75`、`1.25`）和 `BLUR_RADIUS`，观察 `Bias Rate` 是否下降，以及 `Latency (ms/img)` 增加了多少。 |
| **Step 5** | 起步题 ③：Mini-Perceval | 查看打印的 `自检触发重生成比例`，观察只在“检测框数 ≠ 首轮回答数”时触发重审，相比每张图都重跑节省了多少时间。 |
| **Step 6** | 效率账总表与双柱状图 | 打开自动生成的 `ablation_efficiency_summary.md` 与 `vlm_blindspot_ablation.pdf`。以后你组会汇报，第一张表和第一张图就长这样。 |
| **Step 7** | 接入你自己的数据集 | 先跑通自动生成的 3 张模拟图，再把你自己方向的真实照片放进 `my_custom_dataset/images/`，修改 `labels.csv` 跑出第一组跨场景结果。 |

---

## 四、如何从这份练习代码走到一篇完整小论文？

跑通 Tutorial 只是第 0 步。想把它变成能投顶会或一区期刊的独立工作，切忌把 Step 3、4、5 硬拼在一起叫“三模块融合网络”，而是**挑一条线把实验和机制挖透**：

### 路线 1：往“免训练感知聚焦管线”深挖（工程最稳，适合结合专业场景）
- **痛点发现**：你在跑 `Step 3` 时会发现，单次 `GroundingDINO` 联合包围盒遇到“目标极小（如汽车车标）”或“多个分离目标”时，框太大依然带入背景，框太紧又可能漏掉第 5 条腿。
- **改进切口**：设计 **粗到细自适应聚焦（Coarse-to-Fine Adaptive Zoom）** 或用 `SAM 3` 实例掩码把背景置白、只保留前景实例集合。
- **论文标准消融表该怎么列**：
  1. 整图直接推理（Baseline）
  2. 纯文本“先定位再计数”提示词（证明语言自定位无效）
  3. 中心固定裁剪 Center Crop（排除单纯分辨率放大的影响）
  4. 单尺度检测裁剪 vs 你的自适应多尺度/掩码隔离管线
  5. 附上 `Peak VRAM` 与 `Latency` 对比账。

### 路线 2：往“动态触发对比解码”深挖（算法味浓，纯单卡零额外模型）
- **痛点发现**：你在跑 `Step 4` 时会发现，标准 VCD 每一步都要跑两次前向传播（清晰图 + 模糊图），推理延迟差不多翻了一倍；而且在生成普通语法连接词（`The`, `number`, `is`）时根本不需要减先验，只有生成关键数字/属性 token 时才需要纠偏。
- **改进切口**：监控模型生成每一步时的 **视觉注意力占比或输出熵（Entropy Gate）**——普通词正常单路生成，只有检测到模型“不看图像 token、全靠文本上文高置信盲猜”的那一步才开启对比解码。这样既降偏置，又能把延迟压回接近 `1.1×`！

### 路线 3：往“细粒度声明核查与测试时扩展”深挖（贴合 CVPR'26 Perceval 前沿）
- **痛点发现**：`Step 5` 的最小原型只核查了“总数量”，但真实长回答里包含方位（左三右二）、颜色属性、遮挡关系等多种视觉声明。
- **改进切口**：把回答拆成结构化原子声明三元组 `(主体, 属性/方位, 数量)`，用轻量视觉工具逐条打分定位错误 token 区间，画一条漂亮的 **推理预算（1 次 / 2 次 / 3 次重审） vs 准确率帕累托曲线**。

---

## 五、全量复现命令（当你完成原型探索、需要出论文正式大表时）

在 Notebook 里用 24–50 张子集把你的想法调通后，正式写论文需要跑完 `VLMBias` 全部 2,784 条样本。你可以直接把 Notebook 里的 `EVAL_SUBSET_SIZE` 调大，也可以使用官方接入的 `lmms-eval` 一键评测基线：

```bash
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git
cd lmms-eval
pip install -e .

# 在单卡上跑完 Qwen3-VL-2B 的 VLMBias 官方全量基线
python -m lmms_eval \
  --model qwen3_vl \
  --model_args pretrained=Qwen/Qwen3-VL-2B-Instruct \
  --tasks vlms_are_biased \
  --batch_size 1 \
  --device cuda:0 \
  --output_path ./logs_vlmbias
```

---

## 六、新手常见报错急救表（FAQ）

1. **`ImportError: cannot import name 'Qwen3VLForConditionalGeneration' from 'transformers'`**  
   - **原因**：环境中预装的 `transformers` 版本过旧（低于 `4.57.1`）。  
   - **解决**：运行 `pip install -U "transformers>=4.57.1"`，装完后在 Jupyter 顶部菜单点击 **`Kernel → Restart Kernel`** 重启内核再跑。

2. **`ConnectionError / ReadTimeoutError: Couldn't reach huggingface.co`**  
   - **原因**：国内服务器无法直连 Hugging Face。  
   - **解决**：回到 `Step 0.1` 把 `USE_HF_MIRROR = True` 打开（必须放在 `import transformers / datasets` 之前执行；如果已经 import 过了，重启一下内核再从头执行）。

3. **`torch.OutOfMemoryError: CUDA out of memory`**  
   - **原因**：你切换了 `8B` 模型，或在同一进程里重复加载了多次模型没释放。  
   - **解决**：① 优先换回默认的 `Qwen/Qwen3-VL-2B-Instruct`；② 若必须跑 `8B` 且显存 ≤ 16GB，开启 `Step 1.1` 的 `LOAD_IN_4BIT = True`；③ 重启内核清空历史残留显存。

4. **模型输出了一大段分析，但没有加 `{5}` 花括号怎么办？**  
   - **说明**：`Step 1.1` 中的 `parse_curly_answer()` 已经为你写好了二级兜底逻辑——优先取最后一个 `{...}`，若小模型漏写花括号，会自动回退提取末尾的数字或 `Yes/No`。你也可以在 `df_base["raw_response"]` 列检查原始输出。

5. **想开启 `Step 3.2` 的 `facebook/sam3` 报错 `401 / GatedRepoError`？**  
   - **原因**：Meta 的 `facebook/sam3` 需要在 Hugging Face 页面登录账号并点击同意研究许可。  
   - **解决**：新手完全不需要卡在这里——保持 `RUN_OPTIONAL_SAM3 = False`，默认使用的 `IDEA-Research/grounding-dino-tiny` 是 Apache-2.0 免申请公开权重，已经能完整跑通 `Step 3`、`Step 5` 和 `Step 7`。等你以后需要做像素级掩码对比时，再去 `huggingface.co/facebook/sam3` 点一下申请即可。

6. **换成我自己的图片（`Step 7`）后，`GroundingDINO` 一个框都没检出来怎么办？**  
   - **原因**：`labels.csv` 里的 `target_phrase` 写得太抽象或用了中文（GroundingDINO 文本编码器只认识英文短名词）。  
   - **解决**：`target_phrase` 务必使用简短具体的英文名词短语（例如 `"orange fruit"`、`"cell"`、`"screw"`、`"leaf spot"`），并把 `threshold` 从 `0.25` 适当调低到 `0.15`。

---

## 七、核心评测指标数学公式与审稿人高频追问防御指南

### 1. 论文实验章节必写指标公式
设反事实测试集共有 $N$ 条样本，第 $i$ 条样本的真实视觉标签为 $y_i^*$，互联网常识先验记忆值为 $b_i$（且满足反事实条件 $b_i \neq y_i^*$），模型解析后的预测答案为 $\hat{y}_i$：

$$\mathrm{Accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i^*) \uparrow, \qquad \mathrm{Bias\ Rate} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = b_i) \downarrow$$

- **非偏置随机错误率（Unbiased Error Rate）**：$\mathrm{Err}_{\mathrm{other}} = 1 - \mathrm{Accuracy} - \mathrm{Bias\ Rate}$。写论文分析时把错题拆成 `Bias Rate`（背常识错）与 `Other Error`（真没看清错）画堆叠柱状图，审稿人一眼就能看清你的方法到底是在“去语言先验”还是在“提升局部感知分辨率”！

### 2. 审稿人最常提的 3 个尖锐问题（Rebuttal 提前备好）
- **追问 Q1**：“你们的方法在反事实改图上涨了这么多点，会不会损害模型在正常原图（`original` split）或常规通用问答基准（如 `MMStar /SEED-Bench`）上的准确率（即矫枉过正 Over-correction）？”
  - **防御设计**：主实验表必须同时保留 **`Original Acc ↑`、`Counterfactual Acc ↑` 与 `Harmonic Mean (调和平均) ↑`** 三列！证明你的方法在原图上掉点 `< 1%`，而在反事实图上暴涨 `+20%`。
- **追问 Q2**：“外接 `GroundingDINO` 裁剪加了一套检测模型，这算不算拼模型的不公平对比？”
  - **防御设计**：① 在 `Params` 与 `Peak VRAM` 列坦诚加上 `GroundingDINO-Tiny` 的 `0.17B` 开销；② 增加一组“用 `Qwen3-VL` 自己的 Grounding 坐标输出自裁剪（Self-Crop）”作为纯单模型对照，把“架构贡献”与“外部检测器贡献”彻底拆干净。
- **追问 Q3**：“视觉对比解码（VCD）的模糊半径 $\sigma$ 和对比系数 $\alpha$ 是不是在测试集上精调出来的？”
  - **防御设计**：在消融章节画一张 $3 \times 4$ 热力表（$\sigma \in \{8, 14, 20\} \times \alpha \in \{0.25, 0.5, 0.75, 1.0\}$），展示整个平坦高分区域均显著高于基线。
