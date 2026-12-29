# 从 0 到 1 上手物理光学与非 RGB 感知：新手实战手册

配套代码：[`04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](./04_Physics_NonRGB_ZeroToOne_Lab.ipynb)  
依赖清单：[`requirements.txt`](./requirements.txt)  
返回本系列首页：[`README.md`](./README.md)

这份手册专门解答单卡新手最常问的一个顾虑：**“实验室没有几十万的偏振相机、事件相机或热像仪，我能做物理光学与非 RGB 视觉课题吗？”**

答案不仅是可以，而且这恰恰是普通课题组避开大厂算力内卷、冲刺高水平论文的最佳切口。ECCV 2026 Oral & 最佳论文提名 `Poppy` 与 `Match-Any-Events` 揭示了同一个底层逻辑：**非 RGB 模态缺乏亿级配对训练数据，从头训大模型必然过拟合；最聪明的打法是“冻结现成开源 RGB 大基座 + 把大学物理光学方程或轻量多时间尺度体素写成纠偏约束”**。没有硬件时，“物理前向方程精确仿真 + 公开真实基准集评测”就是整个光学视觉社区公认的标准范式。

---

## 一、零门槛环境准备（三选一）

### 方案 A：Google Colab 免费版（零配置推荐）
1. 一键打开：  
   [在 Google Colab 中打开 `04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb)
2. 顶部菜单 `代码执行程序` → `更改运行时类型` → 选择 **`T4 GPU`**（全程峰值显存仅约 **1.4 GB**）。
3. 依次运行 `Step 0` 至 `Step 7`，无需手动下载任何外部数据包。

### 方案 B：国内算力云（AutoDL / 矩池云 / 实验室单卡）
```bash
git clone https://github.com/Qiang-Z/Awesome-CV-2027-Newcomer.git
cd Awesome-CV-2027-Newcomer/series/04-physics-non-rgb
pip install -r requirements.txt
```
打开 Notebook 后将 `Step 0.1` 的 **`USE_HF_MIRROR = True`** 打开，即可通过国内镜像高速拉取全公开免申请的 `depth-anything/Depth-Anything-V2-Small-hf` 与 `facebook/dinov2-small`。

### 方案 C：本地电脑 Conda 环境
```bash
conda create -n physics_cv python=3.11 -y && conda activate physics_cv
pip install -r requirements.txt
jupyter lab 04_Physics_NonRGB_ZeroToOne_Lab.ipynb
```

---

## 二、核心物理概念白话拆解（5 分钟读懂大学光学怎么变成 PyTorch 代码）

1. **四向偏振相机拍到了什么？（斯托克斯矢量 $S_0, S_1, S_2$）**  
   普通 RGB 相机只记录光强，丢掉了光波电场的振动方向。分焦平面偏振相机一次快门同时记录 $0^\circ, 45^\circ, 90^\circ, 135^\circ$ 四个偏振片角度的光强 $I_0, I_{45}, I_{90}, I_{135}$。只需两行加减法就能算出：
   - 总光强 $S_0 = \frac{1}{2}(I_0 + I_{45} + I_{90} + I_{135})$
   - 偏振差分分量 $S_1 = I_0 - I_{90}$，$\ S_2 = I_{45} - I_{135}$
   - **线偏振度（DoLP）** $\rho = \frac{\sqrt{S_1^2 + S_2^2}}{S_0}$：曲面越倾斜（天顶角 $\theta$ 越大），偏振度规律性越强！
   - **线偏振角（AoLP）** $\phi = \frac{1}{2}\operatorname{atan2}(S_2, S_1)$：直接锁定表面法线在图像平面上的朝向方位角！

2. **为什么纯偏振相机单打独斗不行，非要“RGB 大基座 + 偏振物理”互补？**  
   - **纯 RGB 的死穴**：遇到纯黑金属（信噪比极低）、镜面强高光（把灯泡反光当成几何凸起）或彩绘假纹理时，几何估计彻底崩盘。
   - **纯偏振的死穴**：偏振角 $\phi$ 天生存在 **$180^\circ$（$\pi$）凹凸翻转歧义**（分不清朝左斜还是朝右斜），且在镜面高光区偏振角会突然跳变 **$90^\circ$（$\pi/2$）**。
   - **`Poppy` 的绝妙互补**：用冻结 RGB 大基座提供粗略的半球朝向先验（打破 $180^\circ$ 歧义），再用精确的菲涅尔方程在测试时把暗黑区、高光区和无纹理曲面的法线细节拉回物理真值！

3. **为什么事件相机（Event Camera）能免疫高速运动模糊？**  
   普通相机曝光 `20 ms` 会把期间所有轨迹糊成一团；事件相机每个像素独立监测对数亮度变化 $|\Delta \ln I| \ge C$，以微秒级输出 $(x, y, t, p)$。但若把整段事件简单累加（`Step 4` 的 `Naive Event Accumulation`），照样会重影！只有用 **指数时间曲面（Exponential Time-Surface）** 提取最新微秒时刻的多尺度边缘并滤除孤立热噪声，才能直接喂给冻结 `DINOv2` 做零样本特征匹配。

---

## 三、Notebook 七步通关与读数指南

| 步骤 | 代码模块 | 跑完重点检查什么？ |
| :--- | :--- | :--- |
| **Step 0** | 环境与随机种子 | 确认 `outputs_physics_lab/` 与 `failure_cases/` 创建成功。 |
| **Step 1** | 冻结基座 + 物理前向引擎 | 观察单样本诊断图：黑曜石强高光球冠上 RGB 基座法线在高光斑处出现明显凹陷畸变，而 `DoLP / AoLP` 保持完美同心圆几何。 |
| **Step 2** | 8 场景批量基线评测 | 查看 `RGB_MAE (°) ↓`：哑光白瓷误差较小，但暗黑高光与伪纹理曲面角误差飙升，错例自动存入 `failure_cases/`。 |
| **Step 3** | 起步题 ①：Mini-Poppy 引导 | 基座可训参数为 **0**，仅 70 步测试时物理优化，观察全集平均角误差 `MAE` 下降 **30%+**，`error_map` 大片亮斑消失。 |
| **Step 4** | 起步题 ②：事件向 DINOv2 匹配 | 对比严重正交运动模糊下的 `MMA@1patch (%) ↑`：模糊 RGB 匹配大幅滑坡，而多时间尺度稀疏事件曲面显著追平无模糊上限。 |
| **Step 5** | 起步题 ③：斯托克斯物理去眩光 | 观察强表面眩光剥离前后，下游冻结 `DINOv2-Small` 特征余弦保真度与前景分割 `IoU` 的大幅跃升。 |
| **Step 6** | 效率账本 + 300-DPI 论文组图 | 打开 `physics_nonrgb_ablation.pdf` 矢量三联图与 `.md` 定量汇总表。 |
| **Step 7** | 自定义真实非 RGB 数据接口 | 检查自动生成的 `./my_custom_nonrgb_data/sample_01_polarization/refined_normal_vis.png`。 |

---

## 四、如何从这份练习代码深化成独立顶会 / 一区顶刊论文？

1. **路线 1：面向扩散/前馈几何大基座的自适应混合反射偏振引导（对标 ECCV / CVPR）**
   - **升级切口**：真实物体往往是“局部漫反射 + 局部金属/清漆高光”连续过渡的混合材质。把 `Step 3` 的二值高光判别升级为**测试时联合估计逐像素镜面混合权重 $w_{\mathrm{spec}}(x,y) \in [0,1]$ 与折射率 $\eta(x,y)$**，接入官方 `Lotus-v2` 或 `MoGe-2` 基座，在公开真实偏振基准 `NeRSP`、`PISR`、`DiLiGenT-Pi` 上刷出免训练新 SOTA。
   - **必备消融表**：`RGB Only` vs. `+ AoLP Loss` vs. `+ AoLP + DoLP Loss` vs. `+ Joint Specular-Diffuse Weighting (Ours)`。

2. **路线 2：极轻量跨模态适配器（1M 参数内）对齐稀疏事件 / 热红外与冻结 `DINOv2 / SAM`（对标 ECCV / RA-L / TMM）**
   - **升级切口**：`Step 4` 完全免训练已展现出惊人潜力。在此基础上，仅在冻结 `DINOv2` 的 Patch Embedding 前插入一个 **`<0.5M` 参数的多时间尺度可学习时空卷积头 + 稀疏 Token 门控**，用合成运动模糊–事件对自监督蒸馏特征一致性（无需人工标注！），即可在 `DSEC` / `MVSEC` 夜间高速 SLAM 与宽基线匹配上大幅超越专用重型事件网络。

3. **路线 3：偏振/多光谱物理分解赋能水面无人船、农业湿润冠层或工业透明件质检（对标 CVPR / 行业一区顶刊）**
   - **升级切口**：将 `Step 5` 的斯托克斯高光–漫反射物理分解嵌入水面漂浮物分割、温室湿润叶片病害早期识别或手机玻璃盖板微划痕检测流水线前端，设计端到端可微的偏振去眩光–特征增强联合模块，既物理可解释又具备极强落地说服力。

---

## 五、代表论文官方仓库与公开真实数据集入口

```bash
# 1. Poppy (ECCV 2026 Oral & Best Paper HM · 免训练偏振引导单目表面法线估计)
git clone https://github.com/irnkim/poppy.git

# 2. Match-Any-Events (ECCV 2026 · 零样本抗运动模糊事件相机宽基线匹配)
git clone https://github.com/spikelab-jhu/Match-Any-Events.git
```

常用免硬件公开真实数据集检索清单：
- **真实偏振三维/表面法线集**：`NeRSP`、`PISR`、`SfPUEL`、`DeepSfP`、`DiLiGenT-Pi`
- **真实事件相机高速/暗光集**：`DSEC`（车载高速立体事件+RGB）、`MVSEC`、`ECD`
- **真实热红外/多模态夜间感知集**：`LLVIP`、`FLIR ADAS`、`M3FD`

---

## 六、新手常见报错急救表（FAQ）

1. **偏振角优化后凹凸反了（法线朝内翻）？**：说明丢掉了 RGB 基座的半球锚定项 `loss_prior`，或者把 `AoLP` 的周期写成了 $2\pi$ 而不是 $\pi$（切记偏振方位角损失里必须是 `cos(2 * (phi_pred - phi_obs))` 系数 `2.0`！）。
2. **高光中心出现一圈环形伪影？**：镜面反射偏振方向与漫反射相差 $90^\circ$（$\pi/2$），务必检查高光主导掩码 `is_spec_dom` 是否对 `aolp_obs` 做了 `- 0.5 * pi` 校正。
3. **真实 12-bit / 16-bit 偏振相机 RAW 图怎么读？**：不要先过相机的非线性 Gamma 曲线！斯托克斯加减法必须在**线性辐射度空间（Linear Radiance）**下进行；读取 16-bit PNG/TIFF 后直接除以 `65535.0` 再算 $S_0, S_1, S_2$。
4. **分焦平面（DoFP）偏振相机马赛克图怎么拆成 4 张图？**：Sony IMX250MZR 每 $2\times2$ 像素块依次排列 `[90°, 45°; 135°, 0°]`（具体顺序查相机手册），用切片 `raw[0::2, 0::2]` 等拆出四通道并双线性插值对齐即可送入 `Step 7.1`。
5. **事件流时间戳单位不一致（微秒 vs 秒）？**：先做最小–最大归一化 `t_norm = (t - t.min()) / (t.max() - t.min() + 1e-8)` 映射到 `[0, 1]`，再调用 `events_to_multiscale_timesurface`，与硬件时钟频率彻底解耦。
6. **国内网络拉取 Hugging Face 基座超时？**：将 `Step 0.1` 的 `USE_HF_MIRROR = True` 打开后重启内核运行即可。

---

## 七、物理光学与表面法线评测公式速查卡及审稿防御指南

### 1. 论文必写物理成像方程与评价指标公式
- **四向线性偏振斯托克斯参量解算**：
  $$S_0 = \frac{I_0 + I_{45} + I_{90} + I_{135}}{2}, \quad S_1 = I_0 - I_{90}, \quad S_2 = I_{45} - I_{135}$$
  $$\mathrm{DoLP} = \frac{\sqrt{S_1^2 + S_2^2}}{S_0} \in [0, 1], \qquad \mathrm{AoLP} = \frac{1}{2}\operatorname{atan2}(S_2, S_1) \in \left[-\frac{\pi}{2}, \frac{\pi}{2}\right]$$
- **表面法线国际通用四项指标**（设前景有效像素集合为 $\Omega$，单位预测法线 $\hat{\mathbf{n}}_p$，单位真值法线 $\mathbf{n}_p^*$）：
  $$e_p = \arccos\!\big(\operatorname{clip}(\hat{\mathbf{n}}_p^\top \mathbf{n}_p^*, -1, 1)\big) \times \frac{180^\circ}{\pi}$$
  论文表格固定并列汇报：**`Mean Angular Error (MAE °) ↓`**、**`Median (°) ↓`**、**`RMSE (°) ↓`** 以及内点百分比 **`% < 11.25° ↑ / % < 22.5° ↑ / % < 30° ↑`**。

### 2. 标准递进消融表与审稿人高频追问防御
- **测试时物理引导标准四行消融表**：
  1. `Frozen RGB Backbone Only`（如 `Depth-Anything-V2 / Lotus-v2 / MoGe-2` 直接预测）
  2. `+ Diffuse AoLP Azimuth Loss Only`（不区分镜面高光 $90^\circ$ 跳变，证明高光区会出现环状伪影）
  3. `+ Specular-Aware AoLP + RGB Hemisphere Prior`（消除高光 $90^\circ$ 跳变与 $180^\circ$ 凹凸翻转歧义）
  4. `+ Fresnel DoLP Zenith Consistency + Edge-Aware TV (Full Ours)`（天顶角与方位角完整物理闭合）。
- **审稿人高频追问防御**：
  - **Q1**：“电介质菲涅尔方程假设折射率 $\eta = 1.5$，如果真实场景里既有塑料（$\eta \approx 1.46$）、玻璃（$\eta \approx 1.52$）又有金属导体（复折射率）怎么办？” → **回答**：① 在 `1.33 ~ 1.65` 常见电介质区间做 $\eta$ 敏感性消融，证明法线天顶角对 $\eta$ 微小波动非常鲁棒（误差变化 `< 0.4°`）；② 对金属高导电区，主要依靠偏振方位角 $\mathrm{AoLP}$ 约束（方位角与折射率数值无关！）并自适应调低漫反射 $\mathrm{DoLP}$ 项权重。
  - **Q2**：“测试时逐图梯度优化需要几十毫秒到几百毫秒，能否做到实时？” → **回答**：可进一步用测试时物理优化好的伪真值，在单卡上反向蒸馏一个轻量前馈偏振残差修正头（把 70 步迭代摊销为 1 次 `5 ms` 前馈推理），兼顾零标注物理准确性与实时帧率！
