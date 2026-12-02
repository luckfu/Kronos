# Kronos Wave 6（`G41` 滚动重训 SOP + `G42` 异构非 Kronos 储备）与 12 月生产预制基建事前登记方案（2026-11-30）

> **严格防泄漏、零偷看与现网隔离声明**：
> - 所有线上核心资产保持 **100% 原封不动**：[`head_val_alpha1e4.npy`](deploy/oracle-kronos/head_val_alpha1e4.npy)、[`prediction_drill.py`](deploy/oracle-kronos/prediction_drill.py)、[`modal_app.py`](deploy/modal/modal_app.py)、[`service.py`](serverless/service.py)、12 月主封存轨（[`20261125_sealed_review_dec_prereg_cn.md`](finetune/reports/20261125_sealed_review_dec_prereg_cn.md)、[`eval_sealed_review_dec.py`](finetune/gpu_alpha/eval_sealed_review_dec.py)）及平行观察轨（[`20261128_sealed_secondary_w4w5_prereg_cn.md`](finetune/reports/20261128_sealed_secondary_w4w5_prereg_cn.md)、[`eval_sealed_secondary_w4w5_dec.py`](finetune/gpu_alpha/eval_sealed_secondary_w4w5_dec.py)）；
> - `2026-10-24+` 封存验收窗预测打分零读取、零跑分；每日守门脚本 [`check_sealed_readiness.py`](finetune/gpu_alpha/check_sealed_readiness.py) 严格限制仅读取市场基础行情（OHLCV / `adj_factor`）与影子任务完成标记，物理不打开任何 `ranking.csv` 或 `predictions.jsonl`；
> - GPU 实验 **`G41`** 与 **`G42`** 全部样本严格截止 **`<= 2026-10-23`**，属于 12 月换头裁定之后的新一代运维/储备研发，绝不混入 12 月冻结名单。

---

## 1. 四线并行工程路线图

1. **路线 1 · 生产极简双核预制上线包（“裁定即切流”）**：
   - 新增 [`dual_core_v2.py`](serverless/dual_core_v2.py)（封装 `C2` + `4.1M Mini / G40 FT-Mini` 特征抽提与 `FUSE_VAL_1E4`、`ENS_W2F_C2_MINI29`、`NOG32_LIGHT_MINIC2_DISTILL6`、`W5_LIGHT_NOG32_G40_FTMINI` 截面对账融合）、独立 Modal 应用 [`modal_app_v2_dual_core.py`](deploy/modal/modal_app_v2_dual_core.py) 与影子演练脚本 [`shadow_v2_drill.py`](deploy/oracle-kronos/shadow_v2_drill.py)，并通过张量逐位一致性单测（`< 1e-5`）。
2. **路线 2 · 冻结权重保险箱 + “零偷看”封存门槛守门器**：
   - 新增 [`pack_frozen_weights_vault.py`](finetune/gpu_alpha/pack_frozen_weights_vault.py) 归档全套 `<= 2026-07-02` 冻结权重与 SHA256 清单（同步推流 Kaggle 私有保险箱数据集 `wynstonliu/kronos-w2w5-frozen-weights-vault`）；
   - 新增 [`check_sealed_readiness.py`](finetune/gpu_alpha/check_sealed_readiness.py) 每日收盘自动输出 `口径 B >= 20 / 口径 A >= 10 / 常态 >= 8` 精确到期天数与最早达标投影。
3. **路线 3 · 因果执行护盾与缓冲持仓账本工程化**：
   - 新增 [`causal_shield_ledger.py`](finetune/gpu_alpha/causal_shield_ledger.py) 实现 `G_BREADTH`、`G_BREADTH_VEL`、`G_HAZARD_G38`、`G_HYBRID_MIN` 与 `MCB` 日度单向棘轮状态机，并在合成 50 日多涨跌停市场下保证与 [`eval_no_g32_and_midcycle_shield.py`](finetune/gpu_alpha/eval_no_g32_and_midcycle_shield.py) 日度净值 **`< 1e-12` 逐比特一致**。
4. **路线 4 · 闲置双卡 T4 配额转化新一代技术储备（严格 `<= 2026-10-23`）**：
   - **4A · 实验 `G41`（`wynstonliu` 2×T4，[`g41_rolling_recalibration_sop_entry.py`](finetune/gpu_alpha/g41_rolling_recalibration_sop_entry.py)）**：
     - 检验上线后的**滚动重训 SOP（Recalibration Half-Life Study）**；
     - Part A：跨越 `Q3_25 .. Q2_26`（`2025-07-01 .. 2026-07-02`）四个季度、严格执行 **>= 20 日历日（>= 12 交易日）`D10` Purge Embargo** 的前向扩展重训（指数衰减半衰期 `HL ∈ {inf, 360, 180, 90}` 交易日 vs 静态冻结 `<= 2025-06-10`）；
     - Part B：以 `<= 2026-08-26`（最晚 `D10` 标签日 `2026-09-09 < 2026-09-15`，绝对零泄漏）在 `C2 + Mini`（`7,188d`）上执行 purged 重训（`HL ∈ {inf, 180, 90}`），在干净 `Seg B`（`2026-09-15 .. 2026-10-23`，`25` 天）上对比 `FROZEN_0702` 与三种半衰期重训在 Ridge、`DualTailMLP` 与 `LGBM` 上的 Rank IC、NIC 与 `step=5/10` 实盘收益/Calmar 变化。
   - **4B · 实验 `G42`（`user281434` 2×T4，[`g42_hetero_chronos_micro_entry.py`](finetune/gpu_alpha/g42_hetero_chronos_micro_entry.py)）**：
     - **零 Kronos 异构基建**：结合 Amazon 非 Kronos 时序基座 **`Chronos-Bolt-Small`（`amazon/chronos-bolt-small`）** 的多步分位数路径（`d5/d10` 中位预测、离散度与尾部偏度）及末层 Patch 表征（`1024d`），加上 **`36d` 纯因果 OHLCVA 微观结构几何因子**（隔夜 vs 日内、上下影线拒斥、Amihud 非流动性冲击、量价相关性、上下行已实现半方差、回撤距离等）；
     - 严格沿用 `train <= 2026-04-30` / `VAL_SEL 05-18..07-02` / 终拟合 `<= 2026-07-02`，评估 65 天 OOS（`2026-07-17 .. 2026-10-23`）独立预测能力、与 `C2` / `FT-Mini` / `CrashShield` 的低相关正交性（目标日度秩相关 `< 0.25`），以及跨范式融合增量。
