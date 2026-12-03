# Kronos Wave 7（Modal V2 金丝雀影子双轨 + 零 Chronos V2.1 `36d` 微观 + 5 年 PIT 基本面 + Study `E3` + 精准守门驾驶舱）事前登记（2026-12-03）

> **严格防泄漏、零偷看与现网隔离声明**：
> - **现网 V1 与 12 月封存轨 100% 原封不动**：[`head_val_alpha1e4.npy`](deploy/oracle-kronos/head_val_alpha1e4.npy)、[`prediction_drill.py`](deploy/oracle-kronos/prediction_drill.py)、[`daily_prediction_scheduler.sh`](deploy/oracle-kronos/daily_prediction_scheduler.sh)、[`modal_app.py`](deploy/modal/modal_app.py)、[`service.py`](serverless/service.py)、`/opt/kronos-web/` 生产服务及 `/opt/kronos-web/data/prediction_shadow/*/full_market/*` 保持绝对零修改；12 月主轨（[`20261125_sealed_review_dec_prereg_cn.md`](finetune/reports/20261125_sealed_review_dec_prereg_cn.md)、[`eval_sealed_review_dec.py`](finetune/gpu_alpha/eval_sealed_review_dec.py)）及平行观察轨（[`20261128_sealed_secondary_w4w5_prereg_cn.md`](finetune/reports/20261128_sealed_secondary_w4w5_prereg_cn.md)、[`eval_sealed_secondary_w4w5_dec.py`](finetune/gpu_alpha/eval_sealed_secondary_w4w5_dec.py)）保持绝对零修改。
> - **严格零偷看 `2026-10-24+` 封存窗**：所有离线研究（`E3`、`V2.1 Micro36`、`PIT Fundamentals`、`G43`、`G44`）严格执行 `train <= 2026-04-30`、`VAL_SEL 2026-05-18 .. 2026-07-02`、`refit <= 2026-07-02`，并统一在 65 天样本外（`2026-07-17 .. 2026-10-23`，`335,312` 行）评测，绝不计算或读取 `2026-10-24+` 的未来收益与候选打分表现。
> - **线上影子与驾驶舱物理隔离**：Modal V2 金丝雀（`kronos-dual-core-v2-canary`）与日终影子演练（[`shadow_v2_drill.py`](deploy/oracle-kronos/shadow_v2_drill.py)）仅将当期前瞻打分与因果风控状态落盘至 `<date>/v2_dual_core/`，绝不接触未来行情；WebUI 新增驾驶舱接口 `/api/system/shield-and-readiness` 仅读取 `summary.json` 市场宽度与缓存状态 JSON，物理不打开任何 `ranking.csv` 或 `predictions.jsonl`。

---

## 五线并行事前研究与工程设计

### 1. 路线 5 · 守门器精确开箱日历与 WebUI 风控/封存驾驶舱
- **精确日历升级**：修正 [`check_sealed_readiness.py`](finetune/gpu_alpha/check_sealed_readiness.py) 对 `NORMAL_ACTIVE >= 8` 的估算口径——严格对齐口径 B（`asof >= 2026-10-26`）累计常态日计数，将未到期信号日按当日宽度拆分出在途候选（`breadth >= 30%`）与已锁定防御日（`breadth < 30%`），并结合 10 个交易日 `D10` 结算滞后外推真正最早可能开箱日（基于截至 `2026-12-01` 的统计与 `12-02` 宽度回升状态，预计为 `2026-12-24`）及剩余交易日数（`16` 天）。
- **零偷看驾驶舱**：在 [`webui/app.py`](webui/app.py) 与 [`webui/templates/daily_rankings.html`](webui/templates/daily_rankings.html) 展示 `CausalRegimeShield` 日度建议档位（`G_BREADTH_VEL` / `MCB`、3 日/5 日宽度斜率）、12 月封存开箱倒计时与 V2 影子金丝雀运行状态。

### 2. 路线 4 · Study `E3`：组合执行层行业集中度上限与波动率倒数配权（纯 CPU）
- **核心问题**：现有 `SlotPortfolioLedger` 对 Top `10/20` 采用无行业约束等权配置，存在单一题材过热后同步回撤风险。
- **事前规则**：在 [`causal_shield_ledger.py`](finetune/gpu_alpha/causal_shield_ledger.py) 中向后兼容扩展 `max_per_sector` 与 `sizing_mode="inv_vol20"`（保持默认参数与原版 `< 1e-12` 逐比特一致），由 [`eval_e3_sector_vol_execution.py`](finetune/gpu_alpha/eval_e3_sector_vol_execution.py) 在 65 天 OOS（`2026-07-17 .. 2026-10-23`）上系统评测 `W5_LIGHT_NOG32_SUPER_MINIC2`、`W5_LIGHT_NOG32_G40_FTMINI`、`NOG32_LIGHT_MINIC2_DISTILL6`、`SUPER_MINIC2 + 10% G42` 与 `W5_NOG32_CRASH_SHIELD_APEX` 在 `step ∈ {5, 10}`、`k ∈ {10, 20}`、三大护盾档位（`RAW` / `G_HYBRID_MIN` / `G_HYBRID_MIN_MCB`）及额外单边滑点/冲击成本（`0 / 10 / 20 bp`）下的收益、最大回撤与 Calmar 变化。

### 3. 路线 2 · Wave 7 `V2.1`（`G43`）：剥离 Chronos，原生 `36d` 纯因果微观结构因子直融双核
- **研究动机**：`G42` 消融显示降回撤主力来自纯 CPU 零显存的 `36d` 因果微观结构几何因子（单柱 `IC 0.2201`, `Seg B 0.336`），而非 `Chronos-Bolt-Small`（`IC 0.1268`, `Seg A 0.084`）。
- **工程与评测设计**：
  1. 在 [`dual_core_v2.py`](serverless/dual_core_v2.py) 原生内置 `extract_36d_microstructure_batch` 与 `"v21_micro36"` 特征档位，零 GPU 显存开销直接提特征；
  2. 本地 65 天 OOS 严格对照验证：剥离 Chronos 仅以 `5%–15%` 融入纯微观结构柱 `p_g42_micro_cvar` 对比完整 `G42_HETERO_ENS`；
  3. 预制 5 年全周期 Kaggle GPU 入口 `G43`（[`g43_dualcore_micro36_v21_entry.py`](finetune/gpu_alpha/g43_dualcore_micro36_v21_entry.py) + [`push_g43.py`](finetune/gpu_alpha/push_g43.py)）：在冻结 `ft_mini_l30/l45` + `C2`（`5,918d`）上直接拼接 `36d` 微观结构特征（`5,954d`），于 `<= 2026-07-02` 联合训练线性、3-seed 门控双尾 MLP、跨股注意力与隔离 LightGBM 头。

### 4. 路线 3 · Wave 7 `G44`：生产库 5 年 PIT 财务基本面中性化增量与排雷开关研究
- **数据纪律**：仅从 `public.stock_fundamental_history` 导出 `pub_date IS NOT NULL AND pub_date <= '2026-10-23' AND stat_date <= '2026-09-30'` 的严格 Point-in-Time 财报数据（[`export_pit_fundamentals_dataset.py`](finetune/gpu_alpha/export_pit_fundamentals_dataset.py)）。
- **核心假说**：早期 `NONPV`（`20261115`）失效的主因在于市值/行业风格剧烈反转；若在信号日横截面先对 `sector + log_mcap` 做残差中性化（`PIT_NEUT_RIDGE` / `PIT_NEUT_LGBM`），并测试基于盈利/现金流/杠杆恶化复合排名的 **PIT 财务暴雷前 10% 剔除开关（Distress Veto）**，检验能否在严格零泄漏前提下提供 `< 0.15` 秩相关的真跨维正交防护。同步预制 5 年 GPU 融合入口 `G44`（[`g44_pit_fundamental_veto_and_film_entry.py`](finetune/gpu_alpha/g44_pit_fundamental_veto_and_film_entry.py) + [`push_g44.py`](finetune/gpu_alpha/push_g44.py)）。

### 5. 路线 1 · Modal `Dual-Core V2` 金丝雀部署与 `2026-12-02` 全市场影子双轨演练
- 上传 `scratch/frozen_weights_vault_w2w5` 至 Modal Volume `kronos-w2w5-frozen-weights-vault`，完整发布 [`modal_app_v2_dual_core.py`](deploy/modal/modal_app_v2_dual_core.py)（使用现有 `kronos-inference-secret` 鉴权并完整挂载 `finetune/gpu_alpha` 依赖）；
- 升级 [`shadow_v2_drill.py`](deploy/oracle-kronos/shadow_v2_drill.py) 支持分批 `float16` base64 回传、全市场（`N > 4,300`）精确截面 z-score、`G39/G40/V2.1 Micro36` 多头打分、`CausalRegimeShield` 决策与断点续跑，配套 [`run_shadow_v2_daily.sh`](deploy/oracle-kronos/run_shadow_v2_daily.sh) 在线验证并完成 `2026-12-02` 首日全市场影子演练。
