# KLT-GS 复现代码说明（基于官方 HAC++ 二次开发）

本目录是论文 **《KLT-GS: Just Noticeable Difference Perceptual Prior-Guided Compression for 3D Gaussian Splatting》（ACM MM 2026）** 的完整复现实现，直接构建在官方开源底座 **`YihangChen-ee/HAC-plus`** 之上。

---

## 一、新增与改动的代码清单（严格对齐论文公式）

| 模块 | 文件路径 | 对应论文内容 |
| :--- | :--- | :--- |
| **模块一：块级 KLT-CPC 感知图（`L-map`）** | `klt_gs/klt_cpc.py`<br>`scripts/precompute_lmap.py` | **Section 4.1**：亮度转换 → $8\times 8$ 非重叠分块 → KLT 主成分变换 + KLT-JND Weibull 模型（$\beta=894.16, \eta=0.99805$）计算每块 CPC 数量 $L \in [1, 64]$ 并生成全图 `L-map`。 |
| **模块二：CUDA 光栅化反投射（`GPI` & `GPS`）** | `submodules/diff-gaussian-rasterization/`<br>(`cuda_rasterizer/forward.{h,cu}`, `rasterizer.{h,cu}`, `rasterize_points.{h,cu}`, `ext.cpp`, `diff_gaussian_rasterization/__init__.py`) | **Eq. (1) & Eq. (9)**：在不破坏原版 `rasterize_gaussians` 接口的前提下，新增 `rasterize_gaussians_klt` 在前向 alpha-blending 时同步用 `atomicAdd` 累计每个高斯的 $\text{GPI}_i = \sum O_i L(p)^\beta T_p \alpha_i(p)$ 与 $\text{GPS}_i = \frac{1}{N_i}\sum L(p)$。 |
| **模块三：`AAP` 剪枝与 `DDT` 动态维数截断** | `klt_gs/pruning_and_ddt.py`<br>`scene/gaussian_model.py`<br>`gaussian_renderer/__init__.py`<br>`train.py` | **Eq. (2)-(4) & Eq. (8)-(11)**：<br>1. `accumulate_klt_stats`：子高斯聚合成锚点 `API`（累加）与有效高斯 `Avg_GPS`（EMA $\alpha=0.2$ 更新 `APS`）；<br>2. `apply_klt_aap_pruning`：加密结束后按累计 `API` 保留头部 $\eta=0.9$ 锚点；<br>3. `apply_klt_ddt`：代入 $d = 16.5 + 0.8 e^{0.055 \cdot \text{APS}^T}$ 构造 50 维前 $d$ 位为 1 的二值掩码，保持共享 MLP 与 HAC++ 解码器 100% 兼容。 |
| **验证与一键脚本** | `tests/test_klt_gs_math.py`<br>`scripts/run_klt_gs_ablation.sh` | Mac CPU 静态语法与数学验证脚本 + Linux GPU 服务器 Table 4 四组消融一键运行脚本。 |

---

## 二、上传到 Linux + NVIDIA GPU 服务器后的 3 步运行指南

### 第 1 步：配好环境并编译修改后的 CUDA 光栅化器
```bash
# 1. 创建 conda 环境（与 HAC++ 官方一致，建议 CUDA 11.8/12.1 + PyTorch 2.x）
conda env create -f environment.yml
conda activate HAC_plus

# 2. 编译安装其他子模块 + 我们改造后的 diff-gaussian-rasterization
cd submodules
unzip -q simple-knn.zip && pip install -e simple-knn --no-build-isolation
unzip -q gridencoder.zip && pip install -e gridencoder --no-build-isolation
unzip -q arithmetic.zip && pip install -e arithmetic --no-build-isolation

# 关键：直接编译已解压并集成 KLT-GS 反投射的 diff-gaussian-rasterization 目录！
pip install -e diff-gaussian-rasterization --no-build-isolation
cd ..

# 3. 确保 tmc3（MPEG G-PCC）在 PATH 或 utils/gpcc_utils.py 指定路径中
```

### 第 2 步：运行单场景快速验证（推荐先跑 `NeRF_Synthetic/lego`，约 10~15 分钟）
```bash
# 跑完整 KLT-GS（首次运行会自动计算并缓存 L-map，无需手动预处理）
python train.py \
  -s /path/to/nerf_synthetic/lego \
  -m outputs_klt_gs/lego/klt_gs_full \
  --eval \
  --gpu 0 \
  --lmbda 0.004 \
  --use_klt_gs \
  --klt_beta 0.1 \
  --klt_eta 0.9 \
  --klt_alpha 0.2 \
  --klt_lmap_dir /path/to/nerf_synthetic/lego/klt_lmaps
```

### 第 3 步：一键跑完论文 Table 4 全部 4 组消融对比
```bash
bash scripts/run_klt_gs_ablation.sh /path/to/nerf_synthetic/lego lego 0
```
该脚本会自动依次运行：
1. `01_baseline_hacpp`（原版 `HAC++`）
2. `02_baseline_ddt`（仅开启 `--enable_ddt`）
3. `03_baseline_aap`（仅开启 `--enable_aap`）
4. `04_klt_gs_full`（完整 `--use_klt_gs`，同时开启 AAP + DDT）

运行日志 `outputs.log` 中会自动打印：
- `[KLT-GS] AAP Pruning: ... (Prune_Ratio = XX.XX%)`（对照论文 **Table 5**）
- `[KLT-GS] DDT Activated: Dim_mean = XX.XX, Dim_Var = XX.XX`（对照论文 **Table 5**）
- `Encoded sizes in MB: ... Total ...` 与 `PSNR / SSIM / LPIPS / Test FPS`（对照论文 **Table 1 / 2 / 4 / 6**）

---

## 三、重要超参数速查（严格对齐论文 Section 5.1）
- `--klt_beta 0.1`：Eq. (1) 中 $L(p)^\beta$ 动态范围压缩指数
- `--klt_eta 0.9`：Eq. (4) 中 AAP 累计重要性保留比例
- `--klt_alpha 0.2`：Eq. (11) 中 APS 的 EMA 平滑系数
- `--klt_prune_iter 15000` / `--klt_ddt_iter 15000`：默认在锚点加密结束（`opt.update_until = 15000`）时触发剪枝与维数截断
- `--lmbda`：HAC++ 码率惩罚权重（论文对比通常取 `0.004` 或 `0.001`~`0.004`，可根据目标码率点调整）
