#!/usr/bin/env python3
"""Production Causal Execution Shield & Stateful Buffered Slot Portfolio Ledger.

Implements exact causal gates (`G_BREADTH`, `G_BREADTH_VEL`, `G_HAZARD_G38`, `G_HYBRID_MIN`,
`MCB_PANIC_TIER`) and buffered slot portfolio accounting (`step in {5,10}`, `k in {10,20}`,
30% keep buffer, A-share `one_up`/`one_down`/`~traded` locks, and downward-only mid-cycle MCB).
"""
from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _mod in ("sklearn", "sklearn.linear_model", "xgboost"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        if _mod == "sklearn.linear_model":
            _m.Ridge = object
        if _mod == "xgboost":
            _m.XGBRegressor = object
        sys.modules[_mod] = _m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OOS_MOD = ROOT / "finetune" / "oos_eval" / "base_clean_sealed_oos"
for _p in (ROOT, HERE, OOS_MOD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BUFFER_KEEP_FRACTION = 0.30


def compute_hazard_gate_tiers(
    breadth_ma20: pd.Series,
    p_crash_hazard: pd.Series,
    warn_thresh: float = 0.55,
    critical_thresh: float = 0.70,
) -> pd.Series:
    """Map causal breadth + G38 crash hazard probability into discrete `{0, 1, 2}` tiers."""
    base = np.where(breadth_ma20 < 0.30, 0, np.where(breadth_ma20 < 0.45, 1, 2))
    out = np.where(
        breadth_ma20 < 0.30,
        0,
        np.where(
            p_crash_hazard >= critical_thresh,
            0,
            np.where(p_crash_hazard >= warn_thresh, np.maximum(base - 1, 0), base),
        ),
    )
    return pd.Series(out.astype(int), index=breadth_ma20.index, name="G_HAZARD_G38")


class CausalRegimeShield:
    """Strictly causal market-breadth, velocity, G38 hazard, and panic circuit breaker gates."""

    @staticmethod
    def compute_gates_from_market(raw_path: Path, haz_path: Path | None = None) -> pd.DataFrame:
        """Compute exact E2 causal gate table indexed by `asof_date`."""
        raw = pd.read_csv(raw_path, dtype={"symbol": str})
        raw["date"] = raw["date"].astype(str)
        traded = raw[raw["volume"] > 0].sort_values(["symbol", "date"]).copy()
        traded["ma20"] = traded.groupby("symbol")["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
        traded["ma5"] = traded.groupby("symbol")["close"].transform(lambda s: s.rolling(5, min_periods=5).mean())

        b20 = (
            traded.dropna(subset=["ma20"])
            .groupby("date")
            .apply(lambda g: float((g["close"] > g["ma20"]).mean()), include_groups=False)
            .rename("breadth_ma20")
        )
        b5 = (
            traded.dropna(subset=["ma5"])
            .groupby("date")
            .apply(lambda g: float((g["close"] > g["ma5"]).mean()), include_groups=False)
            .rename("breadth_ma5")
        )
        reg = pd.concat([b20, b5], axis=1).sort_index()
        reg["delta_b20_5d"] = reg["breadth_ma20"] - reg["breadth_ma20"].shift(5)
        reg["delta_b20_3d"] = reg["breadth_ma20"] - reg["breadth_ma20"].shift(3)
        reg["G_BREADTH"] = np.where(reg["breadth_ma20"] < 0.30, 0, np.where(reg["breadth_ma20"] < 0.45, 1, 2))
        vel_warn = (reg["delta_b20_5d"] <= -0.12) | (reg["breadth_ma5"] < (reg["breadth_ma20"] - 0.10))
        reg["G_BREADTH_VEL"] = np.where(
            reg["breadth_ma20"] < 0.30,
            0,
            np.where(vel_warn, np.maximum(reg["G_BREADTH"] - 1, 0), reg["G_BREADTH"]),
        ).astype(int)

        if haz_path is not None and haz_path.is_file():
            haz_df = pd.read_csv(haz_path)
            haz_df["asof_date"] = haz_df["asof_date"].astype(str)
            haz_idx = haz_df.set_index("asof_date")
            aligned_b20 = reg["breadth_ma20"].reindex(haz_idx.index).ffill().fillna(0.5)
            reg.loc[haz_idx.index, "G_HAZARD_G38"] = compute_hazard_gate_tiers(aligned_b20, haz_idx["p_crash_hazard"])
            reg["G_HAZARD_G38"] = reg["G_HAZARD_G38"].fillna(reg["G_BREADTH"]).astype(int)
        else:
            reg["G_HAZARD_G38"] = reg["G_BREADTH"].astype(int)

        reg["G_HYBRID_MIN"] = np.minimum(reg["G_BREADTH_VEL"], reg["G_HAZARD_G38"]).astype(int)
        panic = (reg["breadth_ma20"] < 0.28) | (reg["delta_b20_3d"] <= -0.15) | (reg["delta_b20_5d"] <= -0.18)
        reg["MCB_PANIC_TIER"] = np.where(panic, 0, np.minimum(2, reg["G_BREADTH_VEL"])).astype(int)
        return reg

    @staticmethod
    def decide_asof_tier(
        breadth_series: pd.Series,
        p_crash_hazard: float | None = None,
    ) -> dict[str, Any]:
        """Compute strictly causal gate decision for the latest date in `breadth_series`."""
        s = breadth_series.sort_index().dropna()
        if s.empty:
            raise ValueError("breadth_series is empty")
        b20_now = float(s.iloc[-1])
        b20_5d_ago = float(s.iloc[-6]) if len(s) >= 6 else b20_now
        b20_3d_ago = float(s.iloc[-4]) if len(s) >= 4 else b20_now
        db5 = b20_now - b20_5d_ago
        db3 = b20_now - b20_3d_ago

        g_b = 0 if b20_now < 0.30 else (1 if b20_now < 0.45 else 2)
        g_vel = 0 if b20_now < 0.30 else (max(g_b - 1, 0) if db5 <= -0.12 else g_b)
        if p_crash_hazard is None:
            g_haz = g_b
        elif b20_now < 0.30 or p_crash_hazard >= 0.70:
            g_haz = 0
        elif p_crash_hazard >= 0.55:
            g_haz = max(g_b - 1, 0)
        else:
            g_haz = g_b
        g_hyb = min(g_vel, g_haz)
        panic = (b20_now < 0.28) or (db3 <= -0.15) or (db5 <= -0.18)
        mcb = 0 if panic else min(2, g_vel)
        return {
            "asof_date": str(s.index[-1]),
            "breadth_ma20": round(b20_now, 6),
            "delta_b20_3d": round(db3, 6),
            "delta_b20_5d": round(db5, 6),
            "G_BREADTH": int(g_b),
            "G_BREADTH_VEL": int(g_vel),
            "G_HAZARD_G38": int(g_haz),
            "G_HYBRID_MIN": int(g_hyb),
            "MCB_PANIC_TIER": int(mcb),
            "target_exposure_ratio": {0: 0.0, 1: 0.5, 2: 1.0}[g_hyb],
        }


@dataclass
class LedgerState:
    """Persistent state of an active buffered K-slot portfolio."""

    symbols: list[str]
    value: np.ndarray
    cash: float = 1.0
    previous_equity: float = 1.0
    active_tier: int = 2
    last_reb_order: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    cash_rebalances: int = 0
    mcb_triggers: int = 0
    mcb_sells: int = 0
    orders: list[int] = field(default_factory=list)


class SlotPortfolioLedger:
    """Stateful buffered K-slot portfolio engine with A-share locks & downward-only MCB ratchet."""

    def __init__(
        self,
        k: int = 10,
        keep_fraction: float = BUFFER_KEEP_FRACTION,
        extra_side_cost: float = 0.0,
        max_per_sector: int | None = None,
        sizing_mode: str = "equal",
    ):
        if sizing_mode not in ("equal", "inv_vol20"):
            raise ValueError(f"Unsupported sizing_mode: {sizing_mode!r}")
        if max_per_sector is not None and int(max_per_sector) < 1:
            raise ValueError(f"max_per_sector must be >= 1, got {max_per_sector}")
        self.k = int(k)
        self.keep_fraction = float(keep_fraction)
        self.extra_side_cost = float(extra_side_cost)
        self.max_per_sector = int(max_per_sector) if max_per_sector is not None else None
        self.sizing_mode = str(sizing_mode)

    @staticmethod
    def pool_percentiles(score_row: np.ndarray, pool: np.ndarray) -> np.ndarray:
        reference = np.sort(score_row[pool])
        out = np.full(score_row.shape, np.nan)
        scored = np.isfinite(score_row)
        out[scored] = np.searchsorted(reference, score_row[scored], side="right") / max(1, len(reference))
        return out

    def build_plan_from_arrays(
        self,
        liquid_mask: np.ndarray,
        score_row: np.ndarray,
        gate_tier: int,
        use_gate: bool,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Compute `(order, keep_mask, target_k)` identically to `nrs.gated_plan`."""
        pool = liquid_mask & np.isfinite(score_row)
        members = np.flatnonzero(pool)
        order = members[np.argsort(-score_row[members], kind="stable")]
        pct = self.pool_percentiles(score_row, pool)
        if not use_gate:
            keep = ~np.isfinite(score_row)
            keep |= pct > 1.0 - self.keep_fraction
            return order, keep, self.k
        g = int(gate_tier)
        if g == 0:
            return np.empty(0, dtype=int), np.zeros(len(score_row), dtype=bool), 0
        target_k = self.k if g == 2 else max(1, self.k // 2)
        keep = ~np.isfinite(score_row)
        keep |= pct > 1.0 - self.keep_fraction
        return order, keep, target_k

    def step_day(
        self,
        state: LedgerState,
        *,
        prev_close: np.ndarray,
        day_open: np.ndarray,
        day_close: np.ndarray,
        traded: np.ndarray,
        one_up: np.ndarray,
        one_down: np.ndarray,
        side_cost: np.ndarray,
        is_rebalance: bool,
        plan_tuple: tuple[np.ndarray, np.ndarray, int] | None = None,
        enable_mcb: bool = False,
        cand_mcb_tier: int | None = None,
        sector_ids: np.ndarray | None = None,
        vol20_row: np.ndarray | None = None,
    ) -> tuple[float, int, float, float]:
        """Advance portfolio state by one execution day matching `run_mcb_gated_slots`."""
        n_symbols = len(state.value)
        held = state.value > 0
        if held.any():
            state.value[held] *= day_open[held] / prev_close[held]

        cost = 0.0
        if is_rebalance:
            assert plan_tuple is not None
            order, keep, target_k = plan_tuple
            if len(order):
                state.last_reb_order = order
            state.active_tier = 0 if target_k <= 0 else (1 if target_k < self.k else 2)
            if target_k == 0:
                state.cash_rebalances += 1
            leaving = held & ~keep
            staying = np.flatnonzero(held & keep)
            if self.max_per_sector is not None and sector_ids is not None and len(staying):
                pos_in_order = {sym: i for i, sym in enumerate(order)}
                staying_sorted = sorted(staying, key=lambda s: pos_in_order.get(s, 10**9))
                kept_count = 0
                sec_counts_keep: dict[int, int] = {}
                for s in staying_sorted:
                    sec = int(sector_ids[s])
                    sec_ok = (sec < 0) or (sec_counts_keep.get(sec, 0) < self.max_per_sector)
                    if kept_count < target_k and sec_ok:
                        kept_count += 1
                        if sec >= 0:
                            sec_counts_keep[sec] = sec_counts_keep.get(sec, 0) + 1
                    else:
                        leaving[s] = True
            elif len(staying) > target_k:
                pos_in_order = {sym: i for i, sym in enumerate(order)}
                staying_sorted = sorted(staying, key=lambda s: pos_in_order.get(s, 10**9))
                for s in staying_sorted[target_k:]:
                    leaving[s] = True
            sells = leaving & traded & ~one_down
            if sells.any():
                proceeds = float(state.value[sells].sum())
                fee = float((state.value[sells] * (side_cost[sells] + self.extra_side_cost)).sum())
                state.cash += proceeds - fee
                cost += fee
                state.value[sells] = 0.0
            held = state.value > 0
            free = max(target_k - int(held.sum()), 0)
            buyable = order[~held[order] & traded[order] & ~one_up[order]]
            if self.max_per_sector is not None and sector_ids is not None:
                sec_counts_held: dict[int, int] = {}
                for hs in np.flatnonzero(held):
                    sec = int(sector_ids[hs])
                    if sec >= 0:
                        sec_counts_held[sec] = sec_counts_held.get(sec, 0) + 1
                chosen: list[int] = []
                for cand in buyable:
                    if len(chosen) >= free:
                        break
                    sec = int(sector_ids[cand])
                    if sec < 0 or sec_counts_held.get(sec, 0) < self.max_per_sector:
                        chosen.append(int(cand))
                        if sec >= 0:
                            sec_counts_held[sec] = sec_counts_held.get(sec, 0) + 1
                buys = np.asarray(chosen, dtype=int)
            else:
                buys = buyable[:free]
            equity = state.cash + float(state.value.sum())
            if len(buys) and state.cash > 1e-9 * equity:
                if self.sizing_mode == "inv_vol20" and vol20_row is not None:
                    v_b = np.clip(
                        np.nan_to_num(vol20_row[buys], nan=0.025, posinf=0.08, neginf=0.008),
                        0.008,
                        0.08,
                    )
                    w_raw = 1.0 / v_b
                    w = w_raw / float(np.mean(w_raw))
                    w = np.clip(w, 0.5, 1.8)
                    w = w * (float(len(buys)) / float(np.sum(w)))
                    budget = min(equity * (float(len(buys)) / float(self.k)), state.cash)
                    alloc = (budget / float(len(buys))) * w
                    rate = side_cost[buys] + self.extra_side_cost
                    state.value[buys] = alloc * (1.0 - rate)
                    state.cash -= float(alloc.sum())
                    cost += float((alloc * rate).sum())
                else:
                    each = min(equity / self.k, state.cash / len(buys))
                    rate = side_cost[buys] + self.extra_side_cost
                    state.value[buys] = each * (1.0 - rate)
                    state.cash -= each * len(buys)
                    cost += float((each * rate).sum())
            state.orders.append(int(sells.sum()) + len(buys))
        elif enable_mcb and cand_mcb_tier is not None:
            cand = int(cand_mcb_tier)
            if cand < state.active_tier:
                state.active_tier = cand
                state.mcb_triggers += 1
            if state.active_tier < 2:
                target_k = 0 if state.active_tier == 0 else max(1, self.k // 2)
                if int(held.sum()) > target_k:
                    if target_k == 0:
                        leaving = held.copy()
                    else:
                        leaving = np.zeros(n_symbols, dtype=bool)
                        staying = np.flatnonzero(held)
                        pos_in_order = {sym: i for i, sym in enumerate(state.last_reb_order)}
                        staying_sorted = sorted(staying, key=lambda s: pos_in_order.get(s, 10**9))
                        for s in staying_sorted[target_k:]:
                            leaving[s] = True
                    sells = leaving & traded & ~one_down
                    if sells.any():
                        proceeds = float(state.value[sells].sum())
                        fee = float((state.value[sells] * (side_cost[sells] + self.extra_side_cost)).sum())
                        state.cash += proceeds - fee
                        cost += fee
                        state.value[sells] = 0.0
                        state.mcb_sells += int(sells.sum())

        held = state.value > 0
        if held.any():
            state.value[held] *= day_close[held] / day_open[held]
        equity = state.cash + float(state.value.sum())
        day_ret = equity / state.previous_equity - 1.0
        exposure = float(state.value.sum()) / equity if equity > 0 else 0.0
        state.previous_equity = equity
        return float(day_ret), int(held.sum()), exposure, cost

    def run_backtest(
        self,
        market,
        scores: np.ndarray,
        gate_scores: np.ndarray,
        rebalance_days: list[int],
        last_day: int,
        *,
        use_gate: bool = True,
        mcb_tier: np.ndarray | None = None,
        enable_mcb: bool = False,
        max_decision_day: int | None = None,
        sector_ids: np.ndarray | None = None,
        vol20_matrix: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run full multi-day ledger simulation matching `run_mcb_gated_slots` to <1e-12."""
        state = LedgerState(symbols=list(market.symbols), value=np.zeros(len(market.symbols), dtype=np.float64))
        rebalance = set(rebalance_days)
        limit_day = rebalance_days[-1] if max_decision_day is None else max_decision_day
        rows = []
        for day in range(rebalance_days[0] + 1, last_day + 1):
            sig = day - 1
            is_reb = sig in rebalance
            plan_tup = (
                self.build_plan_from_arrays(market.liquid[sig], scores[sig], int(gate_scores[sig]), use_gate)
                if is_reb
                else None
            )
            use_mcb_today = bool(enable_mcb and mcb_tier is not None and (not is_reb) and (sig <= limit_day))
            cand_mcb = int(mcb_tier[sig]) if use_mcb_today else None
            ret, names, exp, cost = self.step_day(
                state,
                prev_close=market.close[day - 1],
                day_open=market.open[day],
                day_close=market.close[day],
                traded=market.traded[day],
                one_up=market.one_up[day],
                one_down=market.one_down[day],
                side_cost=market.side_cost[day],
                is_rebalance=is_reb,
                plan_tuple=plan_tup,
                enable_mcb=use_mcb_today,
                cand_mcb_tier=cand_mcb,
                sector_ids=sector_ids,
                vol20_row=(vol20_matrix[sig] if vol20_matrix is not None else None),
            )
            rows.append((market.dates[day], ret, names, exp, cost))
        daily = pd.DataFrame(rows, columns=["date", "ret", "names", "exposure", "cost"]).set_index("date")
        return {
            "daily": daily,
            "orders": state.orders,
            "cash_rebalances": state.cash_rebalances,
            "mcb_triggers": state.mcb_triggers,
            "mcb_sells": state.mcb_sells,
        }

    @staticmethod
    def save_state(state: LedgerState, path: Path) -> None:
        held_idx = np.flatnonzero(state.value > 0)
        payload = {
            "cash": float(state.cash),
            "previous_equity": float(state.previous_equity),
            "active_tier": int(state.active_tier),
            "positions": {state.symbols[i]: float(state.value[i]) for i in held_idx},
            "last_reb_order_symbols": [state.symbols[i] for i in state.last_reb_order],
            "cash_rebalances": int(state.cash_rebalances),
            "mcb_triggers": int(state.mcb_triggers),
            "mcb_sells": int(state.mcb_sells),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def load_state(path: Path, symbols: list[str]) -> LedgerState:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sym_idx = {s: i for i, s in enumerate(symbols)}
        val = np.zeros(len(symbols), dtype=np.float64)
        for s, v in payload.get("positions", {}).items():
            if s in sym_idx:
                val[sym_idx[s]] = float(v)
        order = np.asarray(
            [sym_idx[s] for s in payload.get("last_reb_order_symbols", []) if s in sym_idx],
            dtype=int,
        )
        return LedgerState(
            symbols=list(symbols),
            value=val,
            cash=float(payload["cash"]),
            previous_equity=float(payload["previous_equity"]),
            active_tier=int(payload["active_tier"]),
            last_reb_order=order,
            cash_rebalances=int(payload.get("cash_rebalances", 0)),
            mcb_triggers=int(payload.get("mcb_triggers", 0)),
            mcb_sells=int(payload.get("mcb_sells", 0)),
        )
