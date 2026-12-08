# GPU Alpha Wave 7（Modal V2 金丝雀上线 + Study E3 组合执行 + `V2.1 Micro36` + 5 年 PIT 基本面）阶段报告（2026-12-03）

> **严格防泄漏、零偷看与现网隔离声明**：
> - **现网 V1 与 12 月双封存轨 100% 原封不动**：[`head_val_alpha1e4.npy`](deploy/oracle-kronos/head_val_alpha1e4.npy)、[`prediction_drill.py`](deploy/oracle-kronos/prediction_drill.py)、[`daily_prediction_scheduler.sh`](deploy/oracle-kronos/daily_prediction_scheduler.sh)、[`modal_app.py`](deploy/modal/modal_app.py)、[`service.py`](serverless/service.py) 及 `/opt/kronos-web/data/prediction_shadow/*/full_market/*` 零修改；12 月主轨（[`eval_sealed_review_dec.py`](finetune/gpu_alpha/eval_sealed_review_dec.py)）与平行观察轨（[`eval_sealed_secondary_w4w5_dec.py`](finetune/gpu_alpha/eval_sealed_secondary_w4w5_dec.py)）零修改。
> - **零偷看 `2026-10-24+` 封存窗**：所有离线研究严格执行 `train <= 2026-04-30`、`VAL_SEL 2026-05-18 .. 2026-07-02`、`refit <= 2026-07-02`，并统一在 65 天 OOS（`2026-07-17 .. 2026-10-23`，`335,312` 行）评测；守门器与驾驶舱物理不打开任何 `ranking.csv` / `predictions.jsonl`。

---

## 一、五线并行推进总览（截至 `2026-12-03`）

| 战线 | 核心交付 | 当前状态与实测结果 |
| :--- | :--- | :--- |
| **1. P0 · Modal V2 金丝雀 & 影子底座** | [`modal_app_v2_dual_core.py`](deploy/modal/modal_app_v2_dual_core.py)、[`dual_core_v2.py`](serverless/dual_core_v2.py)、[`shadow_v2_drill.py`](deploy/oracle-kronos/shadow_v2_drill.py)、[`run_shadow_v2_daily.sh`](deploy/oracle-kronos/run_shadow_v2_daily.sh) | **已上线并通过在线验签**：Modal Volume `kronos-w2w5-frozen-weights-vault` 已上传，金丝雀 `kronos-dual-core-v2-canary` `/health` 返回 `200 ok`（20 个线性头、`g39_compact` + `g40_ftmini` + `v21_micro36`）；`--verify-online-endpoint` 实测 `determinism_max_abs_diff = 0.0`、`v21_micro36_fp16_max_abs_diff = 0.0`、`g39/g40_ridge < 7e-5`。 |
| **2. P1 · `V2.1 Micro36` 零 Chronos 本地验证 + `G43` GPU** | [`eval_wave7_v21_micro_and_pit_study.py`](finetune/gpu_alpha/eval_wave7_v21_micro_and_pit_study.py)、[`g43_dualcore_micro36_v21_entry.py`](finetune/gpu_alpha/g43_dualcore_micro36_v21_entry.py)、[`20261204_g43_oos_eval_results.json`](finetune/reports/20261204_g43_oos_eval_results.json) | **本地与 Kaggle `G43` 均已完赛**：`G43` 耗时 `9,630s` 完赛并下载；单柱 `p_g43_micro36_ridge_fwd5_10` 达成 **`IC 0.2427 (ICIR 2.05, NIC 0.1513)`**，`W7_G40_PLUS_G43_25PCT` 取得 `Seg A/B = 0.2254 / 0.2257` 对称表现与 **`Calmar 3.524`**（DD `-6.95%`）。 |
| **3. P1 · 5 年 PIT 基本面本地验证 + `G44` GPU** | [`export_pit_fundamentals_dataset.py`](finetune/gpu_alpha/export_pit_fundamentals_dataset.py)、[`g44_pit_fundamental_veto_and_film_entry.py`](finetune/gpu_alpha/g44_pit_fundamental_veto_and_film_entry.py)、[`eval_g44_oos.py`](finetune/gpu_alpha/eval_g44_oos.py)、[`20261206_g44_oos_eval_results.json`](finetune/reports/20261206_g44_oos_eval_results.json) | **本地与 Kaggle `G44` 均已完赛**：`G44`（`v3`）耗时 `7,017.9s` 完赛并回传 `335,312` 行；FiLM 线性混分略稀释收益，但 **因果财务排雷开关 `p_g44_pit_veto_mask`（`9.85%` 过滤率）** 大幅抬升组合 Calmar：`W7_G40_G44_VETO10` 在 `CAP2_INVVOL RAW` 下取得 **`+30.46% / DD -7.34% / Calmar 4.148`**。 |
| **4. P2 · Study `E3` 组合执行研究（纯 CPU）** | [`causal_shield_ledger.py`](finetune/gpu_alpha/causal_shield_ledger.py)、[`eval_e3_sector_vol_execution.py`](finetune/gpu_alpha/eval_e3_sector_vol_execution.py)、[`20261203_e3_sector_vol_execution_results.json`](finetune/reports/20261203_e3_sector_vol_execution_results.json) | **已完成 300 组网格 + 成本压力测试**：`SUPER_MINIC2`（`step=5, k=10 RAW`）由 `BASE_EQ` `+24.97% / DD -8.24% / Cal 3.031` 跃升至 `CAP2_INVVOL` **`+27.49% / DD -7.46% / Cal 3.687`**。 |
| **5. P2 · 精准守门器 & WebUI 驾驶舱** | [`check_sealed_readiness.py`](finetune/gpu_alpha/check_sealed_readiness.py)、[`webui/app.py`](webui/app.py)、[`daily_rankings.html`](webui/templates/daily_rankings.html) | **截至 `2026-12-03` 已刷新**：宽度 `0.486`（满仓区），在途候选 `3` 天（`11-30 / 12-02 / 12-03`），仍需 `>= 5` 个活跃信号日，最早开箱日 **`2026-12-24`**（`>= 15` 交易日）；新增 `/api/system/shield-and-readiness` 零偷看驾驶舱接口。 |

---

## 二、Study `E3`：行业集中度上限与波动率倒数配权（65 天 OOS，`<= 2026-10-23`）

在完全保持默认 `SlotPortfolioLedger` 与原版回测 `< 1e-12` 逐比特一致的前提下，新增行业上限（`max_per_sector ∈ {2, 3, 4}`）与 20 日反波动率配权（`inv_vol20`，单票相对权重钳位于 `[0.5, 1.8]`）。核心结论如下（详见 [20261203_e3_sector_vol_execution_results.json](finetune/reports/20261203_e3_sector_vol_execution_results.json)）：

| 组合规格 | 模型 | 执行规则 | `RAW` 净收益 / 最大回撤 / Calmar | `G_HYBRID_MIN` 净收益 / 最大回撤 / Calmar |
| :--- | :--- | :--- | :---: | :---: |
| **`step=5, k=10`** | `W5_LIGHT_NOG32_SUPER_MINIC2` | `BASE_EQ`（无上限等权） | `+24.97%` / `-8.24%` / `3.031` | **`+16.17%`** / `-5.58%` / **`2.900`** |
| `step=5, k=10` | `W5_LIGHT_NOG32_SUPER_MINIC2` | `CAP2_EQ`（单行业 `<= 2` 只等权） | `+26.46%` / `-7.72%` / `3.425` | `+15.48%` / `-5.48%` / `2.825` |
| **`step=5, k=10`** | `W5_LIGHT_NOG32_SUPER_MINIC2` | **`CAP2_INVVOL`**（`<= 2` 只 + 反波动） | **`+27.49%` / `-7.46%` / `3.687`** | `+13.84%` / **`-5.05%`** / `2.739` |
| `step=5, k=10` | `W5_LIGHT_NOG32_G40_FTMINI` | `BASE_EQ` | `+25.12%` / `-7.73%` / `3.249` | `+15.08%` / `-5.29%` / `2.852` |
| `step=5, k=10` | `W5_LIGHT_NOG32_G40_FTMINI` | `CAP3_EQ` / `CAP2_INVVOL` | `+26.69% / -8.22% / 3.246`（`CAP3_EQ`） | `+14.56% / -4.96% / 2.937`（`UNCAP_INVVOL`） |
| `step=10, k=10` | `W5_LIGHT_NOG32_G40_FTMINI` | `BASE_EQ` vs `CAP2_EQ` vs `CAP2_INVVOL` | `+21.43% (-8.28%, 2.589)` → **`+22.83% (-8.00%, 2.853)`** | `+12.09% (-4.74%, 2.551)` → `+9.80% (-4.32%, 2.267)` |

- **滑点/冲击成本压力测试（`step=5, k=10`, `W5_LIGHT_NOG32_SUPER_MINIC2`, `RAW`）**：
  - 额外单边 `+0bp`：`CAP2_INVVOL` `+27.49% / -7.46% / Calmar 3.687`（对比 `BASE_EQ` `+24.97% / 3.031`）；
  - 额外单边 `+10bp`：`CAP2_INVVOL` `+26.77% / -7.58% / Calmar 3.530`（对比 `BASE_EQ` `+24.26% / 2.877`）；
  - 额外单边 `+20bp`：`CAP2_INVVOL` **`+26.06% / -7.72% / Calmar 3.377`**（即使单边多扣 20bp 冲击成本，仍显著跑赢 0bp 的 `BASE_EQ`）。
- **执行启示**：无门控或常态持仓下，`CAP2_INVVOL` 能同时抬升收益与压降行业共振回撤；但在强防御门控 `G_HYBRID_MIN` 已经把暴露压到 `~31%` 时，再用 `inv_vol20` 会轻微稀释反弹弹性（此时 `CAP2_EQ` 更均衡）。

---

## 三、Wave 7 本地对照：零 Chronos `V2.1 Micro36` 与 5 年 PIT 财务基本面

详细数据见 [20261203_wave7_v21_and_pit_local_results.json](finetune/reports/20261203_wave7_v21_and_pit_local_results.json)：

### 3.1 Study A：剥离 Chronos 的原生 `V2.1 Micro36`
1. **逐比特对齐**：[`dual_core_v2.py`](serverless/dual_core_v2.py) 内置的 `extract_36d_microstructure_batch` 在 `2026-10-23`（`5,166` 股）上与 Kaggle `G42` `p_g42_micro_cvar` 的皮尔逊相关 **`0.9999999999999978`**、`max_abs_diff = 4.77e-7`。
2. **截面 vs 账本对比**：
   - 纯线性 `V21_MICRO_CVAR_STANDALONE` 单柱截面 **`IC 0.2201`（`NIC 0.1408`, `Seg B 0.3356`）** 已高于 `G42_HETERO_STANDALONE`（`IC 0.1924`）；以 `15%` 融入 `W5_LIGHT_NOG32_G40_FTMINI` 将 65 天 `IC` 从 `0.2230` 推至 **`0.2304`（`ICIR 1.89`, `NIC 0.1484`, `Seg B 0.2279`）**。
   - **关键区分**：仅靠单个线性 `p_g42_micro_cvar` 柱直接硬混 `10%` 到 `SUPER_MINIC2`（`step=5, k=10 RAW BASE_EQ`）净收益会从 `+24.97%` 降到 `+18.05%`（而完整非线性的 `G42_HETERO_ENS` 混 `10%` 为 `+23.18% / DD -6.21% / Calmar 3.733`）。这直接印证了在 Kaggle 上运行 **`G43`**（对 `Mini+C2 + 36d 微观结构` 联合训练 3-seed 门控 MLP、跨股注意力与 LightGBM）的必要性。

### 3.2 Study B：5 年 PIT 财务基本面中性化 + 财务排雷开关（`PIT_VETO10`）
1. **严格 Point-in-Time 覆盖**：`894,884` 行面板（`2026-02-02 .. 2026-10-23`）中，`65` 天 OOS `pub_date <= asof_date` 有效覆盖率 **`98.93%`**，所有 `pub_date <= 2026-10-23`、`stat_date <= 2026-09-30`。
2. **真跨维正交验证**：经过 `FWL(sector + log_mcap + rev10)` 截面中性化后，`PIT_SEC_SIZE_NEUT_ENS` 与 `W5_LIGHT_NOG32_SUPER_MINIC2` / `W5_LIGHT_NOG32_G40_FTMINI` 的日度秩相关分别仅 **`0.0320` / `0.0371`**（彻底摆脱过去 `NONPV` 与市值/反转风格绑定的问题）。
3. **直接混入 vs 底部 10% 排雷开关（`PIT_VETO10`）**：
   - 纯基本面线性打分在 65 天短期内并无直接选股 `IC`（`PIT_SEC_SIZE_NEUT_RIDGE` `IC 0.0010`、`PIT_RAW_RIDGE` `-0.0406`），因此直接按 `5%–10%` 线性混分会明显稀释收益（`SUPER_MINIC2` `RAW` `+24.97% → +13.39%`）。
   - 但作为 **因果底部 10% 排雷开关（`PIT_VETO10`，触发率 `9.99%`）**：在 `CAP2_INVVOL`（`step=5, k=10 RAW`）下将 `SUPER_MINIC2` 的回撤从 `-7.46%` 进一步压低至 **`-7.23%`**（收益 `+26.67%`, **Calmar `3.691`**）；在 `G_HYBRID_MIN`（`BASE_EQ`）下将 `G40_FTMINI` 净收益从 `+15.08%` 略提至 `+15.39%`（Calmar `2.852 → 2.903`）。能否通过条件调制产生更大增益，留待 Kaggle **`G44`**（`PITFiLMDualTailMLP`）裁定。

### 3.3 Kaggle `G43`（`V2.1 Zero-Chronos` 全周期联合训练）65 天 OOS 实测结果
`wynstonliu/kronos-alpha-g43-dualcore-micro36-v21` 在双 T4 上历时 `9,630.3s` 完赛，全部权重与 `335,312` 行 OOS 打分已回传 `scratch/gpu_alpha_g43_out/`，65 天评测（[20261204_g43_oos_eval_results.json](finetune/reports/20261204_g43_oos_eval_results.json)）显示：
- **Day 6–10 延续目标在纯 `36d` 微观结构上大放异彩**：`p_g43_micro36_ridge_fwd5_10` 单柱取得 **`IC 0.2427`、`ICIR 2.05`、`NIC 0.1513`**，且前后半段高度对称（`Seg A 0.2288 / Seg B 0.2658`，`liq10 +2.45%`），彻底弥补了 `cvar` 柱前半段偏弱（`Seg A 0.1544`）的短板；
- **非 Chronos 跨核融合最稳组合**：`W7_G40_PLUS_G43_25PCT`（`75% W5_LIGHT_NOG32_G40_FTMINI + 25% G43_V21_CORE`）把 65 天 `IC` 推至 `0.2250`（`ICIR 1.89`, `Seg A / Seg B = 0.2254 / 0.2257`），`step=5, k=10 RAW BASE_EQ` 收益 **`+24.48%` / 最大回撤 `-6.95%` / `Calmar 3.524`**（对比原版 `G40_FTMINI` `+25.12% / -7.73% / Calmar 3.249`）；在 `G_HYBRID_MIN + CAP2_INVVOL` 下，`W7_SUPER_PLUS_G43_20PCT` 将回撤进一步压低至 **`-4.09%`**（`Calmar 2.941`）。
- **独立非线性头教训**：`G43_V21_NN_LGBM`（未先经强正则过滤、直接把 36d 微观拼接进 MLP/LGBM）在 `Seg A` 偏弱（`0.1308`），独立账本 `Calmar 1.555`；下一代直接保留 **纯线性 `micro36_ridge_fwd5_10` + `G40_FTMINI`** 性价比最高。

### 3.4 Kaggle `G44`（5 年 PIT 基本面 FiLM + 财务排雷开关）65 天 OOS 实测结果
`user281434/kronos-alpha-g44-pit-fundamental-film`（`v3`）历时 `7,017.9s` 完赛，全部产物已下载至 `scratch/gpu_alpha_g44_out/`，通过 [`eval_g44_oos.py`](finetune/gpu_alpha/eval_g44_oos.py) 完成 65 天 OOS 评测（[20261206_g44_oos_eval_results.json](finetune/reports/20261206_g44_oos_eval_results.json)）：
- **正交性与 FiLM 直接混分结论**：纯 PIT 线性柱 `p_g44_pit_neut_ridge` 与 `SUPER_MINIC2` / `G40_FTMINI` 秩相关仅 `0.0605 / 0.0751`（`IC 0.0293`）；经过 FiLM 条件调制后的 `G44_FILM_CORE` 取得 `IC 0.1562`（`NIC 0.1075`、`Seg A/B 0.1147 / 0.2272`），但按 `10%–25%` 直接线性混入 `SUPER_MINIC2` 或 `G40_FTMINI` 会将 `CAP2_INVVOL RAW` 净收益从 `+27.49% / +25.92%` 降至 `+26.23% / +18.15%`。
- **因果底部 10% 财务排雷开关（`p_g44_pit_veto_mask`，触发率 `9.85%`）显效显著**：不改变非排雷股票排序、仅将最差 10% 基本面样本压出多头前排：
  - **`W7_G40_G44_VETO10`**（`W5_LIGHT_NOG32_G40_FTMINI` + `G44` 排雷）：`step=5, k=10 CAP2_INVVOL RAW` 净收益由 `+25.92% / DD -8.29% / Calmar 3.128` 跃升至 **`+30.46% / DD -7.34% / Calmar 4.148`**（`liq_top10_excess` `3.18% → 3.47%`）；在 `G_HYBRID_MIN` 下亦由 `Calmar 2.714` 升至 **`3.207`**（`DD -4.35%`）。
  - **`W7_SUPER_G44_VETO10`**（`W5_LIGHT_NOG32_SUPER_MINIC2` + `G44` 排雷）：`RAW BASE_EQ` 由 `+24.97% / DD -8.24% / Calmar 3.031` 跃升至 **`+28.26% / DD -7.54% / Calmar 3.746`**；`G_HYBRID_MIN CAP2_INVVOL` 回撤进一步降至 **`-3.92%`**（`Calmar 3.591`）。
  - **结论裁定**：PIT 基本面不适合作为短期截面线性和的“选股主因子”，但作为 **因果排雷否决开关（Veto Gate）** 能在不损失短期动能的前提下显著提高多头 Top-10 组合的净收益与回撤比。

---

## 四、后续观察与待收割排期

1. **12 月封存开箱倒计时（截至 `2026-12-03` 收盘）**：见 [20261203_sealed_readiness_status.json](finetune/reports/20261203_sealed_readiness_status.json)，全市场宽度 **`0.486`**（`>= 45%` 满仓区），在途活跃信号日已有 **`3` 天（`11-30`, `12-02`, `12-03`）**，仍需 **`>= 5`** 个宽度 `>= 30%` 的交易日，理论最早可裁定日为 **`2026-12-24`**（至少 **`15`** 个交易日）。
2. **Kaggle `G44` 已完成并评测**：`user281434/kronos-alpha-g44-pit-fundamental-film`（`v3`）已完赛，后续若需上线仅采纳 **`p_g44_pit_veto_mask` 因果排雷开关**，不启用 FiLM 线性混分。
3. **每日 Modal V2 影子落盘**：已部署就绪的 `kronos-dual-core-v2-canary` 已通过 [run_shadow_v2_daily.sh](deploy/oracle-kronos/run_shadow_v2_daily.sh) 完成 `2026-12-04` 首个日终影子落盘（`/opt/kronos-web/data/prediction_shadow/2026-12-04/v2_dual_core/`，`eligible_count = 4315`）。
