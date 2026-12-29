# Post-LLM Computer Vision: A 2027 Newcomer Research Guide (Awesome-CV-2027-Newcomer)

[中文](./README.md) | **English**

A curated research guide, 26 verified top-venue papers (CVPR/ECCV/NeurIPS/ICLR 2026), and single-GPU entry strategies for computer vision newcomers entering the field in 2027.

This repository focuses on **how resource-constrained labs (1–2 consumer GPUs) can avoid foundation-model scaling races and carve out publishable, high-impact research problems**. All paper, project page, and code links below have been individually verified, and every direction ships with a **7-step 0-to-1 runnable Jupyter Lab** using 100% public un-gated weights.

> **Newcomer Playbook**: Read [**`BEGINNER_RESEARCH_PLAYBOOK.md`**](./BEGINNER_RESEARCH_PLAYBOOK.md) *(Chinese)* for a 3-minute direction decision matrix, public benchmark & metric cheat sheets, the 4 standard paper experiment table templates, and an 8-point pre-submission self-audit checklist.

---

## Contents

- [Before Reading Papers: Four Topic-Selection Judgments](#before-reading-papers-four-topic-selection-judgments)
- [2026 Award Paper Wall & Takeaways](#2026-award-paper-wall--takeaways)
- [Six Actionable Directions & Representative Papers](#six-actionable-directions--representative-papers)
  - [01 · VLM Blind Spots & Test-Time Enhancement](#01--vlm-blind-spots--test-time-enhancement)
  - [02 · 3D/4D Reconstruction & Geometric Representation](#02--3d4d-reconstruction--geometric-representation)
  - [03 · Capability Distillation & Edge Small Models](#03--capability-distillation--edge-small-models)
  - [04 · Physical Optics & Non-RGB Perception](#04--physical-optics--non-rgb-perception)
  - [05 · Egocentric Vision & Lightweight Embodied AI](#05--egocentric-vision--lightweight-embodied-ai)
  - [06 · AI4Science & Domain-Specific Vision](#06--ai4science--domain-specific-vision)
- [Six-Month Roadmap & Venue Calendar](#six-month-roadmap--venue-calendar)
- [Zero-to-One Runnable Jupyter Labs & Deep-Dive Series](#zero-to-one-runnable-jupyter-labs--deep-dive-series)
- [6-Page Minimalist Gallery Posters & PDF](#6-page-minimalist-gallery-posters--pdf)

---

## Before Reading Papers: Four Topic-Selection Judgments

1. **UNSOLVED · Foundation models own web-scale visual commonsense, not all of vision.**  
   VLMs excel at describing everyday photos, yet blind spots remain everywhere in dynamic 3D geometry, non-RGB physical imaging, millisecond edge control loops, and cross-domain specialized imagery.
2. **READING · Big labs publish to build foundations; we read them to spot their weak links.**  
   Do not get intimidated by thousand-GPU clusters. Read the last two pages—limitations and failure cases—first. What a frontier model openly admits it struggles with is often your cleanest starting topic.
3. **ENTRY · With limited compute, prioritize test-time calibration, distillation, and physics priors.**  
   On 1–2 consumer GPUs, avoid pre-training from scratch or curating massive datasets. Freezing open foundation models and adding inference-time correction, small-network distillation, or physical/geometric constraints yields the highest return.
4. **TASTE · Diagnosing one real failure mode thoroughly beats stacking three modules on a saturated benchmark.**  
   Chasing +0.3% on saturated benchmarks is increasingly hard to publish. Pinpoint a concrete failure mechanism with clean experiments and offer one minimal, principled fix.

---

## 2026 Award Paper Wall & Takeaways

| # | Paper | Venue & Award | Affiliation | Direction | Links |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 01 | **Efficiently Reconstructing Dynamic Scenes One D4RT at a Time** | CVPR'26 Best Paper | Google DeepMind / UCL / Oxford | 4D Reconstruction | [arXiv](https://arxiv.org/abs/2512.08924) · [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_Efficiently_Reconstructing_Dynamic_Scenes_One_D4RT_at_a_Time_CVPR_2026_paper.html) · [Project](https://d4rt-paper.github.io/) |
| 02 | **Native and Compact Structured Latents for 3D Generation (O-Voxel)** | CVPR'26 Best Student Paper | Tsinghua / MSR / USTC | 3D Generation | [arXiv](https://arxiv.org/abs/2512.14692) · [Code (TRELLIS.2)](https://github.com/microsoft/TRELLIS.2) |
| 03 | **SAM 3D: 3Dfy Anything in Images** | CVPR'26 Honorable Mention | Meta | Single-Image 3D | [arXiv](https://arxiv.org/abs/2511.16624) · [Code](https://github.com/facebookresearch/sam-3d-objects) |
| 04 | **NitroGen: An Open Foundation Model for Generalist Gaming Agents** | CVPR'26 Honorable Mention | NVIDIA / Stanford / Caltech | Generalist Agents | [arXiv](https://arxiv.org/abs/2601.02427) · [Project](https://nitrogen.minedojo.org/) · [Code](https://github.com/MineDojo/NitroGen) |
| 05 | **ChordEdit: One-Step Low-Energy Transport for Image Editing** | CVPR'26 Best Student HM | GDUT / PKU | One-Step Editing | [arXiv](https://arxiv.org/abs/2602.19083) · [Project](https://chordedit.github.io/) · [Code](https://github.com/ChordEdit/ChordEdit) |
| 06 | **Heat Kernel Textures — the Geodesic Gaussians That Do Not Splat** | ECCV'26 Best Paper | Imperial College London | Geometric Representation | [arXiv](https://arxiv.org/abs/2609.07557) · [Project](https://circle-group.github.io/research/HeatKernelTextures/) · [Code](https://github.com/circle-group/hktex) |
| 07 | **Poppy: Polarization-based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation** | ECCV'26 Honorable Mention | Stony Brook | Polarization · Training-Free | [arXiv](https://arxiv.org/abs/2603.27891) · [Project](https://irnkim.github.io/poppy/) · [Code](https://github.com/irnkim/poppy) |
| 08 | **MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting** | NeurIPS'26 Best Paper (E&D) | MIT et al. | Wildlife Benchmark | [arXiv](https://arxiv.org/abs/2609.15780) · [Code](https://github.com/justinkay/movebench) |

> **Takeaway**  
> These eight award winners split into two distinct paths: `D4RT`, `SAM 3D`, and `NitroGen` are compute-heavy foundation builds—use them as tools rather than trying to replicate their scale. Study `Poppy` (training-free polarization physics plugged into frozen backbones), `Heat Kernel Textures` (single-GPU geometric math reformulation), and `ChordEdit` (one-step acceleration of existing generative models). Standing on open backbones with a sharp physical or mathematical insight still wins top awards on a single GPU.

---

## Six Actionable Directions & Representative Papers

### 01 · VLM Blind Spots & Test-Time Enhancement
*Models can see, yet frequently misperceive.*

- **Open-Source Starters**: [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [InternVL3.5](https://github.com/OpenGVLab/InternVL) · [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) · [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)
- **Representative Papers**:
  - **Vision Language Models are Biased** *(ICLR 2026)* — Shows frontier VLMs drop from `100%` to `17.05%` on counterfactual counting (`75.70%` errors match memorized priors). [[arXiv]](https://arxiv.org/abs/2505.23941) [[Project]](https://vlmsarebiased.github.io/) [[Code]](https://github.com/anvo25/vlms-are-biased)
  - **Improving Vision-language Models with Perception-centric Process Reward Models (Perceval)** *(CVPR 2026)* — Claim-level visual verification and token-level error truncation at test time. [[arXiv]](https://arxiv.org/abs/2604.24583) [[Code]](https://github.com/RUCAIBox/Perceval)
  - **Monet: Reasoning in Latent Visual Space Beyond Images and Language** *(CVPR 2026)* — Performs visual reasoning in continuous latent space beyond text-only CoT. [[arXiv]](https://arxiv.org/abs/2511.21395) [[Code]](https://github.com/NOVAglow646/Monet)
- **Public Benchmarks & Core Metrics**: `VLMBias` (`anvo25/vlms-are-biased`), `MMVP`, `HallusionBench`, `POPE`, `CountBench`; report **`Accuracy (%) ↑`**, **`Bias Rate (%) ↓`**, and **`Latency (ms/img) ↓`**.
- **Single-GPU Entry & 0→1 Lab**: Freeze a 2B–8B open VLM and target perceptual blind spots via spatial crop-then-count, contrastive decoding, or claim verification → [Series 01](./series/01-vlm-blind-spots/) · [`01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`](./series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb) ([Open in Colab](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb)).

---

### 02 · 3D/4D Reconstruction & Geometric Representation
*From pixels to interactive worlds.*

- **Open-Source Starters**: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [VGGT](https://github.com/facebookresearch/vggt) · [DUSt3R](https://github.com/naver/dust3r) · [gsplat](https://github.com/nerfstudio-project/gsplat) · [TRELLIS.2](https://github.com/microsoft/TRELLIS.2)
- **Representative Papers** *(see also `D4RT`, `O-Voxel`, `SAM 3D`, `Heat Kernel Textures` above)*:
  - **ZipMap: Linear-Time Stateful 3D Reconstruction via Test-Time Training** *(CVPR 2026)* — Compresses 700+ views in `<10s` via $O(N)$ stateful TTT fast weights (`>20×` faster than $O(N^2)$ attention). [[arXiv]](https://arxiv.org/abs/2603.04385) [[Project]](https://haian-jin.github.io/ZipMap/) [[Code]](https://github.com/haian-jin/ZipMap)
  - **LSRM: High-Fidelity Object-Centric Reconstruction via Scaled Context Windows** *(ECCV 2026 HM · Meta)* — High-fidelity sparse reconstruction with scaled context windows. [[arXiv]](https://arxiv.org/abs/2604.05182) [[Project]](https://lzqsd.github.io/LSRM.github.io/) [[Code]](https://github.com/facebookresearch/Large-Sparse-Reconstruction-Model)
  - **FunRec: Reconstructing Functional 3D Scenes from Egocentric Interaction Videos** *(CVPR 2026)* — Reconstructs articulated URDF/USD scenes (`+50 mIoU`, `5–10×` lower joint error) from everyday interaction videos. [[arXiv]](https://arxiv.org/abs/2604.05621) [[Project]](https://functionalscenes.github.io/)
- **Public Benchmarks & Core Metrics**: `NYUv2`, `ETH3D`, `7-Scenes`, `DTU`, `PartNet-Mobility`; report **`AbsRel ↓ / RMSE ↓ / δ < 1.25 ↑`**, **`Chamfer Distance ↓`**, **`Hinge Axis Err (°) ↓`**, and **`FPS ↑`**.
- **Single-GPU Entry & 0→1 Lab**: Tackle specular/textureless geometric refinement, linear-time stateful streaming, or articulated hinge recovery → [Series 02](./series/02-3d-4d-geometry/) · [`02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](./series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb) ([Open in Colab](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb)).

---

### 03 · Capability Distillation & Edge Small Models
*Foundation-model capability at edge-model cost.*

- **Open-Source Starters**: [DINOv2](https://github.com/facebookresearch/dinov2) · [DINOv3](https://github.com/facebookresearch/dinov3) · [SAM 3](https://github.com/facebookresearch/sam3) · [Wan2.2](https://github.com/Wan-Video/Wan2.2) · [FLUX](https://github.com/black-forest-labs/flux)
- **Representative Papers** *(see also `ChordEdit` above)*:
  - **DrivePI: Spatial-aware 4D MLLM for Unified Autonomous Driving Understanding, Perception, Prediction and Planning** *(CVPR 2026)* — A `0.5B` spatial-aware 4D model beats `7B` general models (`+2.5%` QA, `-70%` collision rate). [[arXiv]](https://arxiv.org/abs/2512.12799) [[Code]](https://github.com/happinesslz/DrivePI)
  - **GenieDrive: Towards Physics-Aware Driving World Model with 4D Occupancy Guided Video Generation** *(CVPR 2026)* — Compact tri-plane world model at `3.47M` parameters and `41 FPS`. [[arXiv]](https://arxiv.org/abs/2512.12751) [[Code]](https://github.com/Huster-YZY/GenieDrive)
  - **Fast-ThinkAct: Efficient Vision-Language-Action Reasoning via Verbalizable Latent Planning** *(CVPR 2026)* — Distills CoT into compact latent planning, cutting latency by `89.3%`. [[arXiv]](https://arxiv.org/abs/2601.09708) [[Project]](https://jasper0314-huang.github.io/fast-thinkact/)
- **Public Benchmarks & Core Metrics**: `Beans` / `PlantVillage`, `CUB-200`, `Cityscapes`, `MVTec-AD`; report **`Top-1 Acc / mIoU ↑`**, deploy **`Params (M) ↓`**, **`FLOPs ↓`**, **`Peak VRAM ↓`**, and GPU/CPU **`FPS ↑`**.
- **Single-GPU Entry & 0→1 Lab**: Distill frozen `DINOv2` into `<0.5M` edge networks, prune background tokens, or compress multi-step trajectories → [Series 03](./series/03-distillation-edge/) · [`03_Distillation_Edge_ZeroToOne_Lab.ipynb`](./series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb) ([Open in Colab](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb)).

---

### 04 · Physical Optics & Non-RGB Perception
*Rich signals beyond standard RGB.*

- **Open-Source Starters**: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [DINOv2/v3](https://github.com/facebookresearch/dinov3) · [SAM 3](https://github.com/facebookresearch/sam3) · [Event-based Vision Resources](https://github.com/uzh-rpg/event-based_vision_resources)
- **Representative Papers**:
  - **Poppy: Polarization-based Plug-and-Play Guidance for Enhancing Monocular Normal Estimation** *(ECCV 2026 Oral & HM · Stony Brook)* — Training-free Stokes-Fresnel polarization guidance reducing MAE by `23–26%` (synthetic) and `6–16%` (real). [[arXiv]](https://arxiv.org/abs/2603.27891) [[Project]](https://irnkim.github.io/poppy/) [[Code]](https://github.com/irnkim/poppy)
  - **Match-Any-Events: Zero-Shot Motion-Robust Feature Matching Across Wide Baselines for Event Cameras** *(ECCV 2026 · JHU / UPenn)* — Multi-timescale sparse event matching achieving `+37.7%` over prior event matchers. [[arXiv]](https://arxiv.org/abs/2604.18744) [[Code]](https://github.com/spikelab-jhu/Match-Any-Events)
  - **HorizonRelight: Relighting Long-horizon Videos Consistently via Diffusion Transformers** *(ECCV 2026 · NVIDIA)* — Long-horizon temporally consistent video relighting. [[arXiv]](https://arxiv.org/abs/2606.29095) [[Project]](https://research.nvidia.com/labs/sil/projects/horizonrelight/)
- **Public Benchmarks & Core Metrics**: `DiLiGenT-Pi / DeepSfP / PISR / NeRSP` (polarization), `DSEC / MVSEC` (events), `LLVIP / M3FD` (thermal); report **`Normal MAE (°) ↓ / % < 11.25° ↑`** and **`MMA@1–3px (%) ↑`**.
- **Single-GPU Entry & 0→1 Lab**: Use physical forward simulation + public benchmarks to guide frozen RGB backbones without buying hardware → [Series 04](./series/04-physics-non-rgb/) · [`04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](./series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb) ([Open in Colab](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb)).

---

### 05 · Egocentric Vision & Lightweight Embodied AI
*Bridging perception and physical action.*

- **Open-Source Starters**: [LeRobot](https://github.com/huggingface/lerobot) · [OpenVLA](https://github.com/openvla/openvla) · [Ego-Exo4D](https://github.com/facebookresearch/Ego4d)
- **Representative Papers** *(see also `NitroGen` above)*:
  - **VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation** *(CVPR 2026 · NVIDIA)* — Scalable visual sim-to-real transfer for humanoid loco-manipulation. [[arXiv]](https://arxiv.org/abs/2511.15200) [[Project]](https://viral-humanoid.github.io/) [[Code]](https://github.com/NVlabs/GR00T-VisualSim2Real)
  - **EgoEdit: Dataset, Real-Time Streaming Model, and Benchmark for Egocentric Video Editing** *(CVPR 2026 · Snap Research)* — Single-GPU real-time streaming egocentric video editing and `100k` hand-preserving dataset. [[arXiv]](https://arxiv.org/abs/2512.06065) [[Code]](https://github.com/snap-research/EgoEdit)
  - **XR-Poser: Accurate Egocentric Human Motion Estimation for AR/VR** *(CVPR 2026)* — Occlusion-robust egocentric 3D body pose estimation for AR/VR. [[Publications]](https://filipmrc.github.io/publications/)
- **Public Benchmarks & Core Metrics**: `Ego-Exo4D / HOI4D / EPIC-KITCHENS / OakInk2`, `LeRobot PushT / ALOHA Sim / LIBERO`; report **`Mean L2 (px) ↓ / PCK ↑`**, **`Success Rate (%) ↑`**, and **`Control Freq (Hz) ↑`**.
- **Single-GPU Entry & 0→1 Lab**: Build streaming occlusion-robust affordance memory, VLA token pruning + action chunking, and visual sim-to-real transfer → [Series 05](./series/05-egocentric-embodied/) · [`05_Egocentric_Embodied_ZeroToOne_Lab.ipynb`](./series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb) ([Open in Colab](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb)).

---

### 06 · AI4Science & Domain-Specific Vision
*Where general-purpose models fail most.*

- **Open-Source Starters**: [MedSAM](https://github.com/bowang-lab/MedSAM) (`flaviagiammarino/medsam-vit-base`) · [SAM 3](https://github.com/facebookresearch/sam3) · [FineVision](https://huggingface.co/datasets/HuggingFaceM4/FineVision)
- **Representative Papers** *(see also `MoveBench` above)*:
  - **Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling (ACORN)** *(NeurIPS 2026 Best Paper)* — Allocates human expert review by downstream scientific information gain to debias survey estimates. [[arXiv]](https://arxiv.org/abs/2609.25657) [[Code]](https://github.com/timmh/acorn)
  - **MDAE: Masked-Diffusion Autoencoders for 3D Medical Vision Representation Learning** *(CVPR 2026)* — Concurrent spatial masking and diffusion denoising for 3D medical volumes. [[PDF]](https://openaccess.thecvf.com/content/CVPR2026/papers/Tu_Masked-Diffusion_Autoencoders_for_3D_Medical_Vision_Representation_Learning_CVPR_2026_paper.pdf) [[Project]](https://jiachentu.github.io/MDAE/)
  - **Zoom-IQA: Image Quality Assessment with Reliable Region-Aware Reasoning** *(ECCV 2026)* — Uncertainty-aware, region-zoom reasoning with `KL-Coverage` RL. [[arXiv]](https://arxiv.org/abs/2601.02918) [[Code]](https://github.com/EthanLiang99/Zoom-IQA)
  - **FineVision: Open Data Is All You Need** *(NeurIPS 2026 Best Paper · HuggingFaceM4)* — `24M` curated, decontaminated open multimodal samples across `185` subsets. [[arXiv]](https://arxiv.org/abs/2510.17269) [[Dataset]](https://huggingface.co/datasets/HuggingFaceM4/FineVision)
- **Public Benchmarks & Core Metrics**: `ISIC / Kvasir-SEG / ACDC` (medical), `PlantDoc / Beans / iWildCam / MoveBench` (agri & ecology); report **`Dice (%) ↑ / IoU (%) ↑`**, **`Scientific Parameter RMSE ↓`**, and **`10-Shot Acc (%) ↑`**.
- **Single-GPU Entry & 0→1 Lab**: Combine domain imagery with test-time bias-field/entropy calibration, targeted expert review (`Mini-ACORN`), and dual mask-diffusion SSL → [Series 06](./series/06-ai4science-domain/) · [`06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](./series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb) ([Open in Colab](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb)).

---

## Six-Month Roadmap & Venue Calendar

- **Months 1–2 · Baseline & Failure Audit**: Reproduce one open-source representative paper end-to-end and categorize 50 failure cases by root cause.
- **Months 3–4 · Fast 20% Prototype**: Validate single-variable changes on a 20% subset within two weeks; pivot immediately if qualitative visualizations do not improve.
- **Months 5–6 · Efficiency Accounting & Writing**: Complete ablations and cross-domain tests, logging parameters, peak VRAM, and FPS from day one; reserve two full weeks to polish teaser figures and narrative flow.
- **Upcoming Deadlines**: `ICCV'27` (Mar 11, 2027 AoE · Hong Kong) · `NeurIPS'27` (May 2027) · `AAAI'28` (Aug 2027) · `ICLR'28` (Sep 2027) · `CVPR'28` (Nov 2027).
- **Rolling Q1 Journals**: `TPAMI`, `TIP`, `TCSVT`, `PR`, `TMI`, `MedIA`, `TGRS`, `ISPRS`, `Comp. Electron. Agric.`

---

## Zero-to-One Runnable Jupyter Labs & Deep-Dive Series

Every single one of the six directions includes **4 minimalist pure-white gallery posters (2700×3600) + a 7-step beginner-friendly 0-to-1 Jupyter Lab + a step-by-step practical manual**. All notebooks use **100% public un-gated weights**, self-contained benchmark data/simulators, and run end-to-end on a single free Google Colab T4 GPU:

| Direction Deep-Dive (4 Posters) | 7-Step Zero-to-One Jupyter Lab | One-Click Cloud Run | Step-by-Step Guide | Open Backbone & Peak T4 VRAM |
| :--- | :--- | :---: | :---: | :--- |
| **[01 · VLM Blind Spots & TTA](./series/01-vlm-blind-spots/)** | [`01_VLM_BlindSpots_ZeroToOne_Lab.ipynb`](./series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/01-vlm-blind-spots/01_VLM_BlindSpots_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/01-vlm-blind-spots/TUTORIAL_0_TO_1.md) | `Qwen3-VL-2B` + `Grounding DINO` (~5.5 GB) |
| **[02 · 3D/4D Geometry & Recon](./series/02-3d-4d-geometry/)** | [`02_3D_4D_Geometry_ZeroToOne_Lab.ipynb`](./series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/02-3d-4d-geometry/02_3D_4D_Geometry_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/02-3d-4d-geometry/TUTORIAL_0_TO_1.md) | `Depth-Anything-V2` + `TTT / Kabsch` (~1.2 GB) |
| **[03 · Distillation & Edge Small Models](./series/03-distillation-edge/)** | [`03_Distillation_Edge_ZeroToOne_Lab.ipynb`](./series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/03-distillation-edge/03_Distillation_Edge_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/03-distillation-edge/TUTORIAL_0_TO_1.md) | `DINOv2-Base` → `0.28M` Edge Student (~1.6 GB) |
| **[04 · Physical Optics & Non-RGB](./series/04-physics-non-rgb/)** | [`04_Physics_NonRGB_ZeroToOne_Lab.ipynb`](./series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/04-physics-non-rgb/04_Physics_NonRGB_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/04-physics-non-rgb/TUTORIAL_0_TO_1.md) | `Depth-Anything-V2` + `DINOv2` (~1.4 GB) |
| **[05 · Egocentric & Lightweight Embodied](./series/05-egocentric-embodied/)** | [`05_Egocentric_Embodied_ZeroToOne_Lab.ipynb`](./series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/05-egocentric-embodied/05_Egocentric_Embodied_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/05-egocentric-embodied/TUTORIAL_0_TO_1.md) | `DINOv2-Small` + Closed-Loop Env (~1.3 GB) |
| **[06 · AI4Science & Domain Vision](./series/06-ai4science-domain/)** | [`06_AI4Science_Domain_ZeroToOne_Lab.ipynb`](./series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Qiang-Z/Awesome-CV-2027-Newcomer/blob/main/series/06-ai4science-domain/06_AI4Science_Domain_ZeroToOne_Lab.ipynb) | [`TUTORIAL_0_TO_1.md`](./series/06-ai4science-domain/TUTORIAL_0_TO_1.md) | `MedSAM` + `DINOv2` + `Mini-ACORN` (~1.9 GB) |

---

## 6-Page Minimalist Gallery Posters & PDF

The repository includes a 6-page high-resolution minimalist gallery poster set (2700×3600 PNGs + merged PDF):

- Merged High-Res PDF: [2027_CV_Newcomer_Posters_6Pages.pdf](./assets/2027_CV_Newcomer_Posters_6Pages.pdf)

| P1 · Cover | P2 · Foreword | P3 · 2026 Award Wall |
| :---: | :---: | :---: |
| ![P1](./assets/posters/2027_CV_Poster_Page_01.png) | ![P2](./assets/posters/2027_CV_Poster_Page_02.png) | ![P3](./assets/posters/2027_CV_Poster_Page_03.png) |

| P4 · Directions 01–03 | P5 · Directions 04–06 | P6 · Execution & Venues |
| :---: | :---: | :---: |
| ![P4](./assets/posters/2027_CV_Poster_Page_04.png) | ![P5](./assets/posters/2027_CV_Poster_Page_05.png) | ![P6](./assets/posters/2027_CV_Poster_Page_06.png) |

---

## Contributing

Pull requests and issues are welcome for new 2026–2027 papers with clean ideas, verified open-source code, and single-GPU reproducibility.

> Pick one small problem, and solve it thoroughly.
