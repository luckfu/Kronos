# 2027-01 双引擎正式交付文档（Modal T4 GPU + 前端重构）

> **发布日期**：2026-12-30
> **交付目标**：面向 2027 年 1 月起正式投入使用的双引擎生产系统，实现 **模型计算 100% 上云（Modal T4 GPU）**、**本机（Oracle）严格零模型推理仅做推拉落盘**、**前端极简化仅保留两套预测方法**。

---

## 一、系统总体架构

```text
Oracle 本机 (零模型计算 / 零 torch & GBDT 依赖)
  ├─ 每日 21:30 盘后 ETL 就绪 (etl_health_status.py ready_for_downstream=true)
  ├─ [轨道 A · 主推] v3_daily_scheduler.sh -> v3_push_pull_drill.py
  │     └─ 读取 120日复权OHLCVA + 因果PIT财报 + 广度序列
  │     └─ HTTPS POST -> Modal T4 GPU (kronos-v3-delivery-inference /predict-v3)
  │     └─ 拉取成品落盘 -> /opt/kronos-web/data/prediction_shadow/<asof>/v3_delivery/
  ├─ [轨道 B · 经典] daily_prediction_scheduler.sh -> prediction_drill.py
  │     └─ HTTPS POST -> Modal T4 GPU (kronos-beta-v1-2-inference /predict-batch) 生成 C2 路径与隐状态
  │     └─ HTTPS POST -> Modal T4 GPU (kronos-v3-delivery-inference /fuse-c2-enhanced) 融合 val_1e4 + G44 排雷
  │     └─ 拉取成品落盘 -> /opt/kronos-web/data/prediction_shadow/<asof>/full_market/
  └─ Flask Web 决策台 (kronos-web.service, https://allmoneybymehold.com/kronos/)
        └─ 只读扫描 prediction_shadow/ 落盘文件，全站仅提供两套预测方法切换
```

---

## 二、两套预测方法与实盘预期

全站已彻底下架过渡期的 `V2 双核风控版` 与 `纯 C2` 排序，仅保留以下两套经 108 个交易日（`2026-07-17..2026-12-28`，约 5.3 个月）全冻结样本外验证的方法：

| 定位 | 方法名称 | 模型内核与风控 | 核心用途 | 2027 保守预期（扣全费打 5~6 折） |
| :--- | :--- | :--- | :--- | :--- |
| **方法一（默认主推）** | **V3 正式交付版** | `G62_FULL`（104维因果量价特征 + 6-Seed DCN + 9 棵机构流动性加权 Tri-GBDT，内置 `G62_GBDT_TRI` 秒级故障热备）+ `G44_PIT_Veto10`（因果财报底部 10% 一票否决）+ `G_BREADTH` 广度护盾 | 主力实盘选股、Top-10 反波动率精选篮子（单行业 ≤2、ADV20 ≥ 5,000 万）、全市场排序与连续强势股 | **带 `G_BREADTH` 实操仓位**：年化 `+15% ~ +28%`，常态回撤 `-2.5% ~ -4.5%`（43日熊市实测 `+0.03%` / DD `-2.11%`）<br>**同屏 `100%` 满仓参考配比**：年化 `+22% ~ +38%`，常态回撤 `-7.0% ~ -10.0%`（65日震荡 `+18.71%` + 43日熊市 `+3.89%`） |
| **方法二（经典对照）** | **C2 预测增强版** | `Kronos-small-0.1-Cosine-C2-Best` + `val_1e4` 512d 隐藏头（50/50 秩融合）+ `G44_PIT_Veto10` 财报排雷 | 唯一保留的 C2 综合排序；完整保留个股 1日/10日收益率预测与右侧抽屉 K 线 + 未来 10 日 P10–P90 预测区间扇形图 | 封窗 43 日 D10 IC `+0.1334` / `LIQ10 +2.65%`（显著优于纯 C2 的 `+0.0878` / `-15.13%`） |

> **说明**：右侧个股详情抽屉中的未来 10 日 K 线扇形图由 `C2 Best` 原生 16 路蒙特卡洛生成路径绘制；`val_1e4` 与 `G44` 为横截面相对强弱/排雷打分器，负责修正全市场排位。在市场整体走弱期（如 `2026-12-29` 全市场 C2 10日预测中位数 `-7.53%`），应以 **V3/C2 增强版排位 + `G44` 排雷 + `G_BREADTH` 护盾** 为决策核心。

---

## 三、核心代码清单

### 1. Modal T4 GPU 云端服务
- [serverless/v3_delivery.py](serverless/v3_delivery.py)：云端推理核心引擎 `V3DeliveryEngine`，封装 `predict_v3_cross_section`（`G62_FULL` + `G62_GBDT_TRI` 热备 + `G44` 排雷 + `G_BREADTH` 护盾 + Top-10 篮子）与 `fuse_c2_enhanced_cross_section`（`C2 + val_1e4 + G44` 融合）。
- [deploy/modal/modal_app_v3_delivery.py](deploy/modal/modal_app_v3_delivery.py)：Modal T4 GPU 镜像定义（App：`kronos-v3-delivery-inference`），直接烘焙 13 个冻结权重文件（11 个 `G62` 权重 + `g44_pit_veto_heads.npz` + `head_val_alpha1e4.npy`），暴露 `/health`、`/predict-v3`、`/fuse-c2-enhanced`。
- [deploy/modal/curl_test_v3.sh](deploy/modal/curl_test_v3.sh)：云端 `/health` 与 `/predict-v3` 端到端冒烟验证脚本。
- [deploy/modal/README.md](deploy/modal/README.md)：更新双 Modal GPU 应用部署说明。

### 2. 本机零模型推拉与调度
- [deploy/oracle-kronos/v3_push_pull_drill.py](deploy/oracle-kronos/v3_push_pull_drill.py)：纯 SQL 读取 + `zlib+base64` 压缩推送 + HTTPS 拉取落盘客户端（AST 单元测试强制校验零 `torch`/`lightgbm`/`xgboost`/`catboost` 导入）。
- [deploy/oracle-kronos/v3_daily_scheduler.sh](deploy/oracle-kronos/v3_daily_scheduler.sh)：独立盘后调度器（工作日 `21:30` 运行，等待 `etl_health_status.py` 就绪后立即推拉，无需等待 C2 跑批）。
- [deploy/oracle-kronos/prediction_drill.py](deploy/oracle-kronos/prediction_drill.py)：新增 `--v3-fuse-url`（默认读 `KRONOS_V3_INFERENCE_URL`），将 `C2` 隐藏状态与财报推送到 Modal `/fuse-c2-enhanced` 完成云端融合并落盘 `top10_c2_enhanced.json`。
- [deploy/oracle-kronos/backfill_v3_from_kaggle_sealed.py](deploy/oracle-kronos/backfill_v3_from_kaggle_sealed.py)：零推理数据格式化工具，将 Kaggle 43 日封窗冻结结果批量转成现网 `v3_delivery/` 目录格式。
- [deploy/oracle-kronos/deploy.sh](deploy/oracle-kronos/deploy.sh)：同步安装新版前端、后端及 V3 推拉调度脚本至 `/opt/kronos-web`。

### 3. Web 后端与前端决策台
- [webui/app.py](webui/app.py)：新增 `/api/v3-delivery/dates`、`/api/v3-delivery`（支持代码/中文简称搜索、行业/市值/股池重排与 `exclude_veto`）；升级 `/api/daily-rankings/dates`（合并 `has_v3`/`has_c2`）、`/api/daily-rankings/consensus`（支持 `method=v3` 与 `c2_enhanced`）、`/api/daily-rankings/<asof>/<symbol>`（支持纯 V3 与双引擎详情无缝展示）及 `/api/system/shield-and-readiness`。
- [webui/templates/daily_rankings.html](webui/templates/daily_rankings.html)：重构为双引擎极简视觉界面，顶部唯一全局方法切换器（`V3 正式交付版` / `C2 预测增强版`）、可视化 `G_BREADTH` 三段市场温度刻度条、Top-10 配比进度条与双轨落盘监控表。

### 4. 专项测试
- [tests/test_v3_delivery_modal_and_ui.py](tests/test_v3_delivery_modal_and_ui.py)：覆盖零本地 ML 导入守卫、13 权重完整性、编解码/护盾/Top-10 流动性与排雷过滤、前端双方法 DOM 唯一切换器校验、Flask 路由实测及密钥/链接卫生扫描。

---

## 四、上线与运维速查

### 1. Modal GPU 镜像部署与冒烟
```bash
modal deploy deploy/modal/modal_app_v3_delivery.py
bash deploy/modal/curl_test_v3.sh
```
当前已部署线上端点（已写入 `/home/opc/.kronos.env` 的 `KRONOS_V3_INFERENCE_URL`）：
`https://luckfu--kronos-v3-delivery-inference-v3deliverymodalservice-web.us-east.modal.run`

### 2. 本机定时任务（Crontab）
```cron
30 21 * * 1-5 /opt/kronos-web/deploy/daily_prediction_scheduler.sh
30 21 * * 1-5 /opt/kronos-web/deploy/v3_daily_scheduler.sh
```
原过渡版 `v2_shadow_scheduler.sh` 已从定时任务移除。

### 3. 手动补跑某日 V3 推拉
```bash
set -a; . /home/opc/.kronos.env; set +a
/data/miniconda3/bin/python /opt/kronos-web/deploy/v3_push_pull_drill.py \
  --asof 2027-01-04 \
  --sector-map /opt/kronos-web/webui/symbol_sector_map.json \
  --output-root /opt/kronos-web/data/prediction_shadow
```

### 4. 已完成上线验收记录（2026-12-30）
- **Modal 云端部署**：`kronos-v3-delivery-inference` 在 `cuda:0`（T4）启动通过，`dcn_models_loaded=6`、`gbdt_models_loaded=9`、`g44_pit_loaded=true`、`val1e4_loaded=true`。
- **全市场真实推拉**：`2026-12-29` 全市场 `4,317` 只股票在 Modal T4 GPU 实时完成推拉落盘（`G62_FULL_G44_VETO10`，`valid_ratio=1.0`，剔除 `431` 只财务预警股，产出 Top-10 精选篮子）。
- **历史回填**：`2026-10-26..2026-12-28` 共 `43` 个交易日已零推理回填至 `/opt/kronos-web/data/prediction_shadow/<asof>/v3_delivery/`（含 `28` 日 C2 历史补齐 G44 排雷）。
- **Web 服务与测试**：`kronos-web.service` 重启后 `/health` 正常；`pytest`（`test_v3_delivery_modal_and_ui.py`、`test_wave7_infra_and_studies.py`、`test_prediction_drill.py`）与 Flask 路由实测、Bun 前端 JS 语法检查、`git diff --check`、密钥扫描全部通过。
- **ETL 说明**：现有日线（`ashare_daily_k` / `ashare_adj_factor`）与财报（`stock_fundamental_history`）ETL 无需重构；仅需在 2027 年 1 月下旬至 4 月年报/一季报季保持原有财报增量任务正常运行。
