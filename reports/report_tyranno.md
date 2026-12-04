# 3D点群ホログラフィー 探索レポート

- 生成日時: 2026-12-04 11:23:04
- 元データ: `reports/history_tyranno.md`
- 結果: **2060.102ms → 3.12ms** (高速化 **660.3×**)
- 実験数: 30 (KEEP 2 / DROP 28)

## メタ進化過程（loop.py 探索戦略の進化）

| 世代 | 日時 | 戦略UP | loop.py 変更(+/-) | この世代の実験 | 世代末 best |
|------|------|--------|-------------------|----------------|-------------|
| gen 1 | 2026-12-04 10:08 | ✅ | +233/-41 | — | — |
| gen 2 | 2026-12-04 10:18 | ✅ | +134/-36 | — | — |
| gen 3 | 2026-12-04 10:28 | ✅ | +87/-25 | — | — |
| gen 4 | 2026-12-04 10:41 | ✅ | +131/-6 | — | — |
| gen 5 | 2026-12-04 10:55 | ✅ | +187/-65 | — | — |

**gen 1 — 戦略アップグレードの実施内容**
- 探索島 追加: `fmm`, `fresnel-fft`, `low-rank`, `lut`, `nufft`
- 関数 追加: `_is_fatal`, `_island_tally`, `_max_idea_sim`, `_target_island`, `classify`
- 追加した機構: 探索島アーカイブ(ISLANDS)、fam 分類関数 classify()、未探索島を強制(MANDATORY)、案の重複・novelty 差し戻し、2段階 相位/振幅 診断、FATAL 早期判定、島 tally のプロンプト注入
- 設定値の調整: presence_penalty: 0.0 → 0.0, 0.6；top_p: 0.80, 0.95 → 0.80, 0.98；MAX_STEPS: 定数 → env5

**gen 2 — 戦略アップグレードの実施内容**
- 関数 追加: `_compact_fb`, `_family_stats`
- 設定値の調整: presence_penalty: 0.0, 0.6 → 0.0, 0.9；temperature: 0.2, 1.0 → 0.2, 1.15

**gen 3 — 戦略アップグレードの実施内容**
- 関数 追加: `_error_memo`

**gen 4 — 戦略アップグレードの実施内容**
- 設定値の調整: temperature: 0.2, 1.15 → 0.2, 0.95；top_p: 0.80, 0.98 → 0.80, 0.95

**gen 5 — 戦略アップグレードの実施内容**
- 関数 追加: `_champion_family`, `_faults_in`

- メタ世代: 5（うち戦略アップグレード採用 5）
- 注: 最後の checkpoint 以降に 30 件の実験が 追加されています（未コミット分）
- 注: 各世代は `evolve.py` が inner loop を実行→`checkpoint gen N` で保存→`opencode run` で `loop.py` を改良→`evolve gen N` でコミット、という手順。失敗時は `git reset --hard` でロールバックされる。

## 現在の champion（採用された改善の連鎖）

| # | 改善 | before → after | sim | peak | 方式 |
|---|------|----------------|-----|------|------|
| 1 | 162.0× | 2060.102 → 12.716ms | 0.9986 | 648.4MB | `low-rank` Batched Per-Point Rank-1 Paraxial Outer Product (Single Matm… |
| 2 | 3.9× | 12.227 → 3.12ms | 0.9014 | 212.4MB | `lut` [lut] Separable 2-D Chirp-PSF FFT Convolution per Depth-Bin … |

## 探索島(family)別 統計

| family | 試行 | 採用 | 成功率 | 最良 after | 最高 sim |
|--------|------|------|--------|------------|----------|
| `lut` | 11 | 1 | 9% | 3.12ms | 0.9014 |
| `fmm` | 9 | 0 | 0% | — | — |
| `low-rank` | 5 | 1 | 20% | 12.716ms | 0.9986 |
| `nufft` | 4 | 0 | 0% | — | — |
| `fresnel-fft` | 1 | 0 | 0% | — | — |

## 採用されなかった理由の内訳

- too-slow: 16
- accuracy: 8
- runtime-error: 4

## 全実験ログ

| # | 判定 | family | 結果 | sim | peak | 方式（アイデア） | 備考 |
|---|------|--------|------|-----|------|----------------|------|
| 1 | ❌ DROP | `fresnel-fft` | — | — | — | Depth-binned Fresnel FFT propagation — Bucket the N points into K≈8 z-bins, scat… | AssertionError: Low reconstructed image accuracy: sim=-0.005 |
| 2 | ❌ DROP | `low-rank` | — | — | — | Rank-M Separable Kernel Scatter — For each of K depth layers, precompute the 2D … | RuntimeError: The size of tensor a (1920) must match the siz… |
| 3 | ✅ KEEP | `low-rank` | 2060.102→12.716ms | 0.9986 | 648.4MB | Batched Per-Point Rank-1 Paraxial Outer Product (Single Matmul) — Using the Fres… |  |
| 4 | ❌ DROP | `nufft` | — | — | — | Per-Z-Slice Non-Uniform FFT via Gaussian Kernel NUFFT — Expand the paraxial chir… | IndexError: index 3 is out of bounds for dimension 1 with si… |
| 5 | ❌ DROP | `fmm` | 4311.258ms | 1.0 | — | Tile-Partitioned Fresnel FFT with Near/Far Field Split — Partition (H,W) into (3… | 4311.258ms, sim:1.0 |
| 6 | ❌ DROP | `lut` | 250.522ms | 0.8811 | — | Precomputed Bilinear Radial-Chirp PSF Scatter-LUT — Tabulate a 2D radial Fresnel… | 250.522ms, sim:0.8811 |
| 7 | ❌ DROP | `nufft` | — | — | — | a) \| [nufft] Separable Chirp-Scaling Omega-K NUFFT (single IFFT + quadratic phas… | (Low accuracy — sim=-0.009 phOnly=-0.015 ampOnly=0.925 signF… |
| 8 | ❌ DROP | `nufft` | — | 0.358 | — | accur) \| [nufft] Depth-Binned Angular-Spectrum Fresnel FFT with Chirp-Scaling Sc… | (Low accuracy — sim=0.358 phOnly=0.054 ampOnly=0.926 signFli… |
| 9 | ❌ DROP | `fmm` | — | 0.059 | — | acc) \| [fmm] Hierarchical Tile-Box Multipole Holography (2-level FMM over depth-… | (Low accuracy — sim=0.059 phOnly=0.019 ampOnly=0.923 signFli… |
| 10 | ❌ DROP | `lut` | 1479.687ms | 0.988 | — | Banded Chirp-LUT Scatter with Cumulative-Sum Tiling (Depth-Binned 1-D Quadratic-… | 1479.687ms, sim:0.988 |
| 11 | ❌ DROP | `lut` | — | 0.002 | — | accu) \| [lut] Chirp-Convolution Holography via Quadratic-Phase Pre/Post-Multiply… | (Low accuracy — sim=0.002 phOnly=0.014 ampOnly=0.003 signFli… |
| 12 | ❌ DROP | `nufft` | — | — | — | [lut] Moment-Corrected Polar-Moment Chirp LUT with Depth-Deramped FFT (4-bin PME… | IndexError: index 3 is out of bounds for dimension 1 with si… |
| 13 | ❌ DROP | `low-rank` | 14.958ms | 0.9287 | — | Separable 1D Chirp-LUT Gather Replacing Elementwise exp() in the Rank-1 Outer-Pr… | 14.958ms, sim:0.9287 |
| 14 | ❌ DROP | `fmm` | — | 0.388 | — | 1-Level Flat-Grid Point-Box FMM with Batched Aggregate Chirp Propagation — Parti… | rec_sim=0.3880 < 0.82 (depths=[0.495, 0.388, 0.473]) |
| 15 | ❌ DROP | `low-rank` | — | 0.0 | — | Batched Z-Bin Chirp-LUT Scatter with Precomputed Gaussian-Pencil Bilinear Interp… | AssertionError: Low reconstructed image accuracy: sim=0.000 |
| 16 | ❌ DROP | `fmm` | — | 0.032 | — | Depth-Bin Chirp-Box FMM with Fully Batched Low-Rank Far-Field Tile Matmul (no Py… | AssertionError: Low reconstructed image accuracy: sim=0.032 |
| 17 | ❌ DROP | `low-rank` | — | 0.0 | — | Analytic 2-D Fresnel PSF LUT with Bilinear Scatter-Add and Tensor-Core Chirp-Gra… | AssertionError: Low reconstructed image accuracy: sim=0.000 |
| 18 | ❌ DROP | `lut` | — | 0.798 | — | FAULT: PHASE wrong (amplitude / r^-1 OK) - per-point pre-phase exp(-ik(x_i^2+y_)… | (sim=0.798 |
| 19 | ❌ DROP | `lut` | 14.523ms | 0.914 | — | [lut] Depth-Binned Separable Chirp-LUT with Batched Tensor-Core Matmul and Inlin… | 14.523ms, sim:0.914 |
| 20 | ❌ DROP | `fmm` | 2599.654ms | 1.0 | — | <fmm> Adaptive Two-Level Box-Tile FMM with Batched Centroid-Aggregate Far-Field … | 2599.654ms, sim:1.0 |
| 21 | ❌ DROP | `lut` | 3187.192ms | 1.0 | — | [lut] PME-Corrected Single Chirp LUT with Per-Point Fractional Offset and Rank-1… | 3187.192ms, sim:1.0 |
| 22 | ❌ DROP | `fmm` | — | 0.3324 | — | [fmm] Two-Pass Separable Chirp FMM: Per-Axis Depth-Binned Box Centroid-to-Tile R… | rec_sim=0.3324 < 0.82 (depths=[0.429, 0.332, 0.421]) |
| 23 | ❌ DROP | `lut` | — | 0.346 | — | FAULT: ALIASING: sampling - band-limit transfer/LUT to optical passband or supe)… | (sim=0.346 |
| 24 | ❌ DROP | `lut` | 1720.75ms | 0.9206 | — | [lut] Radial-Polar PME Chirp-PSF LUT with Fractional-Index Bilinear Scatter and … | 1720.75ms, sim:0.9206 |
| 25 | ✅ KEEP | `lut` | 12.227→3.12ms | 0.9014 | 212.4MB | [lut] Separable 2-D Chirp-PSF FFT Convolution per Depth-Bin with Bilinear Scatte… |  |
| 26 | ❌ DROP | `fmm` | — | 0.2723 | — | [fmm] Fully-Batched Separable Chirp FMM with Aggregate-to-Tile Rank-1 Tensor-Cor… | rec_sim=0.2723 < 0.82 (depths=[0.343, 0.272, 0.325]) |
| 27 | ❌ DROP | `lut` | 3860.225ms | 0.9023 | — | [lut] Direct-Separable Chirp-Kernel Convolution via Depth-Binned Scatter and Two… | 3860.225ms, sim:0.9023 |
| 28 | ❌ DROP | `fmm` | — | — | — | [fmm] Tile-Centric Octree Near/Far FMM with Batched Aggregated Scatter and Share… | torch.OutOfMemoryError: CUDA out of memory. Tried to allocat… |
| 29 | ❌ DROP | `lut` | — | 0.018 | — | FAULT: PHASE wrong (amplitude / r^-1 OK) - per-point pre-phase exp(-ik(x_i^2+y_)… | (sim=0.018 |
| 30 | ❌ DROP | `fmm` | 3206.106ms | 0.9249 | — | [fmm] Per-Point-Phase FMM with Frequency-Domain Tile Far-Field and Spatial Near-… | 3206.106ms, sim:0.9249 |
