from __future__ import annotations

import io
import itertools
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize, brentq
from sklearn.covariance import LedoitWolf
import streamlit as st


# ==============================================================================
# 1. CẤU HÌNH TRANG & CSS
# ==============================================================================
st.set_page_config(
    page_title="Tối ưu hóa danh mục RSI + MACD → Minimum Variance",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--text-color);
            margin-bottom: 0.25rem;
        }
        .sub-title {
            font-size: 0.98rem;
            color: var(--text-color);
            opacity: 0.78;
            margin-bottom: 1.1rem;
        }
        .kpi-card {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.6rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            color: var(--text-color);
            opacity: 0.72;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .kpi-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: var(--text-color);
            margin-top: 0.15rem;
        }
        .kpi-delta {
            font-size: 0.8rem;
            margin-top: 0.15rem;
        }
        .delta-pos { color: #059669; font-weight: 600; }
        .delta-neg { color: #dc2626; font-weight: 600; }
        .delta-neu { opacity: 0.75; }
        .badge-ok {
            display: inline-block;
            background-color: rgba(22, 163, 74, 0.15);
            color: #15803d;
            border: 1px solid rgba(22, 163, 74, 0.3);
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
        .badge-warn {
            display: inline-block;
            background-color: rgba(217, 119, 6, 0.15);
            color: #b45309;
            border: 1px solid rgba(217, 119, 6, 0.3);
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_CANDIDATES = [
    APP_DIR / "HOSE_2020_2023.csv",
    APP_DIR / "data" / "HOSE_2020_2023.csv",
]

MACD_PRESETS = {
    "(12, 26, 9)": (12, 26, 9),
    "(8, 21, 5)": (8, 21, 5),
    "(5, 13, 4)": (5, 13, 4),
    "(10, 30, 9)": (10, 30, 9),
}


@dataclass(frozen=True)
class Config:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_min: float = 50.0
    rsi_max: float = 80.0
    weight_rsi: float = 0.5
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


# ==============================================================================
# 2. HÀM ĐỌC & CHUẨN BỊ DỮ LIỆU
# ==============================================================================
def make_demo() -> pd.DataFrame:
    """Tạo dữ liệu giả lập giống Cell 3 trong notebook để kiểm thử kỹ thuật."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-02", "2023-12-29")
    tickers = [f"DEMO{i:02d}" for i in range(1, 16)]
    market = rng.normal(0.00025, 0.009, len(dates))
    frames = []
    for j, ticker in enumerate(tickers):
        phase = np.sin(np.arange(len(dates)) / 65 + j) * 0.0012
        r = market + phase + rng.normal(0.0002, 0.009 + j * 0.0004, len(dates))
        close = (15 + j) * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(dates)))
        frames.append(
            pd.DataFrame({"date": dates, "ticker": ticker, "Open": op, "Close": close})
        )
    return pd.concat(frames, ignore_index=True)


def _count_csv_lines(raw_bytes: bytes) -> int:
    """Đếm số dòng dữ liệu (bỏ header) để phát hiện dòng bị bỏ qua do lỗi định dạng."""
    if not raw_bytes:
        return 0
    lines = raw_bytes.splitlines()
    return max(0, len([ln for ln in lines[1:] if ln.strip()]))


@st.cache_data(show_spinner=False)
def read_csv_bytes(raw_bytes: bytes) -> tuple[pd.DataFrame, int]:
    """Đọc CSV từ bytes an toàn, loại bỏ cột rỗng dư thừa ở cuối dòng."""
    total_lines = _count_csv_lines(raw_bytes)
    df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False, on_bad_lines="skip")
    # Loại bỏ các cột không tên (sinh ra do dấu phẩy thừa ',,,,,' ở cuối mỗi dòng CSV)
    keep_cols = [
        c for c in df.columns
        if str(c).strip() != "" and not str(c).strip().lower().startswith("unnamed:")
    ]
    df = df[keep_cols]
    skipped = max(0, total_lines - len(df))
    return df, skipped


@st.cache_data(show_spinner=False)
def read_csv_path(path_str: str, mtime: float) -> tuple[pd.DataFrame, int]:
    """Đọc CSV mặc định theo đường dẫn và cache theo thời gian sửa đổi."""
    return read_csv_bytes(Path(path_str).read_bytes())


def prepare_data(
    raw: pd.DataFrame,
    date_format: str | None,
    adjusted: bool = True,
    ffill_prices: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame, dict]:
    """Chuẩn hóa dữ liệu giá theo đúng quy tắc của notebook."""
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()

    op, cl = ("adj_open", "adj_close") if adjusted else ("open", "close")
    required = ["date", "ticker", op, cl]
    has_volume = "volume" in df.columns
    if has_volume:
        required.append("volume")

    missing = [col for col in required if col not in df.columns]
    if missing:
        hint = (
            " (Bạn có thể bỏ chọn 'Sử dụng giá điều chỉnh' nếu file chỉ có cột open/close.)"
            if adjusted and any(c.startswith("adj_") for c in missing)
            else ""
        )
        raise ValueError(f"Thiếu cột bắt buộc: {', '.join(missing)}.{hint}")

    df = df[required].copy()
    if date_format == "auto":
        df["date"] = pd.to_datetime(df["date"], errors="raise")
    else:
        df["date"] = pd.to_datetime(df["date"], format=date_format, errors="raise")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()

    for col in [op, cl]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (df[col] <= 0).any():
            raise ValueError(f"Giá {col} phải lớn hơn 0.")

    zero_vol_count = 0
    if has_volume:
        df["volume"] = pd.to_numeric(df["volume"], errors="raise").fillna(0)
        if (df["volume"] < 0).any():
            raise ValueError("Khối lượng giao dịch (volume) không được âm.")
        zero_vol_count = int((df["volume"] == 0).sum())

    raw_rows = len(df)
    dup_count = int(df.duplicated(subset=["date", "ticker"]).sum())
    df = df.drop_duplicates(subset=["date", "ticker"], keep="last")

    piv_open = df.pivot(index="date", columns="ticker", values=op).sort_index()
    piv_close = df.pivot(index="date", columns="ticker", values=cl).sort_index()
    piv_vol = (
        df.pivot(index="date", columns="ticker", values="volume").sort_index()
        if has_volume
        else None
    )

    missing_close_before_ffill = int(piv_close.isna().sum().sum())
    if ffill_prices:
        piv_close = piv_close.ffill()
        piv_open = piv_open.ffill()

    returns = piv_close.pct_change(fill_method=None)

    stats = {
        "raw_rows": raw_rows,
        "dup_rows_dropped": dup_count,
        "n_days": len(piv_close.index),
        "n_tickers": piv_close.shape[1],
        "start_date": piv_close.index.min(),
        "end_date": piv_close.index.max(),
        "has_volume": has_volume,
        "zero_vol_count": zero_vol_count,
        "missing_close_cells": missing_close_before_ffill,
        "ffill_applied": ffill_prices,
    }
    return piv_open, piv_close, piv_vol, returns, stats


@st.cache_data(show_spinner=False)
def parse_membership_bytes(raw_bytes: bytes) -> dict:
    raw_members = pd.read_csv(io.BytesIO(raw_bytes))
    raw_members.columns = raw_members.columns.astype(str).str.strip().str.lower()
    if "date" not in raw_members.columns or "ticker" not in raw_members.columns:
        raise ValueError("File lịch sử thành viên phải có cột 'date' và 'ticker'.")
    raw_members["date"] = pd.to_datetime(raw_members["date"], errors="raise")
    raw_members["ticker"] = raw_members["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in raw_members.groupby("date")}


# ==============================================================================
# 3. CHỈ BÁO KỸ THUẬT, CHỌN MÃ, TỐI ƯU & BACKTEST (ĐÚNG LOGIC NOTEBOOK)
# ==============================================================================
def compute_indicators(price_panel: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    if not (0 < cfg.macd_fast < cfg.macd_slow and cfg.rsi_period > 0 and cfg.macd_signal > 0):
        raise ValueError("Chu kỳ chỉ báo không hợp lệ (cần 0 < MACD Fast < MACD Slow).")
    delta = price_panel.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_up = gains.ewm(
        alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()
    avg_down = losses.ewm(
        alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()
    rsi = 100 - 100 / (1 + avg_up / avg_down)
    rsi = rsi.mask((avg_up == 0) & (avg_down == 0), 50)

    fast = price_panel.ewm(
        span=cfg.macd_fast, adjust=False, min_periods=cfg.macd_fast
    ).mean()
    slow = price_panel.ewm(
        span=cfg.macd_slow, adjust=False, min_periods=cfg.macd_slow
    ).mean()
    macd = fast - slow
    signal = macd.ewm(
        span=cfg.macd_signal, adjust=False, min_periods=cfg.macd_signal
    ).mean()
    hist = macd - signal
    return {
        "rsi": rsi,
        "macd": macd,
        "signal": signal,
        "hist": hist,
        "hist_norm": hist / price_panel,
    }


def allowed_at(day: pd.Timestamp, all_tickers: pd.Index, membership: dict | None) -> set:
    if membership is None:
        return set(all_tickers)
    known = [d for d in membership if d <= day]
    return membership[max(known)] if known else set()


def select_stocks(
    day: pd.Timestamp,
    cfg: Config,
    ind: dict[str, pd.DataFrame],
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    membership: dict | None = None,
    return_all: bool = False,
) -> pd.DataFrame:
    if cfg.top_n < 1 or not (0 <= cfg.weight_rsi <= 1):
        raise ValueError("Top N phải >= 1; trọng số RSI thuộc [0, 1].")
    frame = pd.DataFrame({k: v.loc[day] for k, v in ind.items()})
    frame["close"] = closes.loc[day]
    past = returns.loc[:day].tail(cfg.lookback)
    enough = (
        past.notna().all()
        if len(past) == cfg.lookback
        else pd.Series(False, index=closes.columns)
    )
    frame = frame.loc[frame.index.isin(allowed_at(day, closes.columns, membership))]
    frame = frame.loc[
        frame["rsi"].between(cfg.rsi_min, cfg.rsi_max)
        & frame["hist"].gt(0)
        & frame["close"].notna()
        & enough.reindex(frame.index, fill_value=False)
    ].copy()
    if frame.empty:
        return frame.rename_axis("ticker").reset_index()

    frame["rank_rsi"] = frame["rsi"].rank(pct=True)
    frame["rank_macd"] = frame["hist_norm"].rank(pct=True)
    frame["score"] = (
        cfg.weight_rsi * frame["rank_rsi"] + (1 - cfg.weight_rsi) * frame["rank_macd"]
    )
    frame = frame.rename_axis("ticker").reset_index()
    ranked = frame.sort_values(["score", "ticker"], ascending=[False, True])
    return ranked if return_all else ranked.head(cfg.top_n)


def optimize_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    cfg: Config,
    returns: pd.DataFrame,
    method: str = "min_variance",
) -> pd.Series:
    names = selected["ticker"].tolist()
    if not 0 < cfg.max_weight <= 1:
        raise ValueError("max_weight phải thuộc (0, 1].")
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n)

    if method == "equal" or n == 1:
        return pd.Series(initial, index=names)
    if method != "min_variance":
        raise ValueError("method không được hỗ trợ.")

    r = returns.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        raise ValueError("Thiếu dữ liệu covariance.")

    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    scale = max(float(np.trace(cov) / n), 1e-12)
    cov = cov / scale

    if np.isclose(invested, n * cfg.max_weight):
        return pd.Series(initial, index=names)

    sol = minimize(
        lambda w: w @ cov @ w,
        initial,
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(0, cfg.max_weight)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - invested,
                "jac": lambda w: np.ones(n),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not sol.success or not np.isfinite(sol.x).all():
        raise RuntimeError(f"Tối ưu thất bại tại {day.date()}: {sol.message}")

    w = sol.x
    if (
        abs(w.sum() - invested) > 1e-7
        or (w < -1e-8).any()
        or (w > cfg.max_weight + 1e-7).any()
    ):
        raise RuntimeError(f"Nghiệm tỷ trọng vi phạm ràng buộc tại {day.date()}.")
    return pd.Series(w, index=names)


def build_schedule(dates: pd.DatetimeIndex) -> dict[pd.Timestamp, pd.Timestamp]:
    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    return {
        dates[dates.get_loc(t) + 1]: t
        for t in month_end
        if dates.get_loc(t) + 1 < len(dates)
    }


def portfolio_backtest(
    cfg: Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    volumes: pd.DataFrame | None,
    returns: pd.DataFrame,
    schedule: dict[pd.Timestamp, pd.Timestamp],
    indicator_cache: dict,
    initial_cash: float,
    cost_rate: float,
    membership: dict | None = None,
    method: str = "min_variance",
    keep_details: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 <= cost_rate < 1:
        raise ValueError("Phí giao dịch (cost_rate) phải thuộc [0, 1).")

    ind_key = (cfg.rsi_period, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    if ind_key not in indicator_cache:
        indicator_cache[ind_key] = compute_indicators(closes, cfg)
    ind = indicator_cache[ind_key]

    dates = closes.index
    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    daily, rebals, trades = [], [], []
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    period = dates[(dates >= start) & (dates <= end)]
    if not len(period):
        raise ValueError("Kỳ đánh giá rỗng.")

    for day in period:
        day_cost = 0.0
        # Nếu mã đang giữ có volume = 0 vào ngày tái cân bằng -> hoãn toàn bộ lần tái cân bằng
        blocked = (
            day in schedule
            and volumes is not None
            and len(holdings) > 0
            and volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
        )
        if day in schedule and not blocked:
            signal_day = schedule[day]
            selected = select_stocks(signal_day, cfg, ind, closes, returns, membership)
            weights = optimize_weights(signal_day, selected, cfg, returns, method)

            op = opens.loc[day]
            if op.reindex(holdings.index).isna().any():
                raise ValueError(
                    f"Thiếu giá Open của mã đang giữ tại {day.date()}; hãy bật Forward-fill hoặc kiểm tra dữ liệu."
                )

            unavailable = op.reindex(weights.index).isna()
            if volumes is not None:
                unavailable |= volumes.loc[day].reindex(weights.index).fillna(0).le(0)
            missing_buy = weights.index[unavailable]
            if len(missing_buy):
                weights.loc[missing_buy] = 0.0

            all_names = holdings.index.union(weights.index)
            old_value = holdings.reindex(all_names, fill_value=0) * op.reindex(
                all_names
            ).fillna(0)
            w = weights.reindex(all_names, fill_value=0)
            before = cash + old_value.sum()
            if before <= 0:
                raise RuntimeError("Equity không dương.")

            def balance(net):
                return net + cost_rate * (net * w - old_value).abs().sum() - before

            net = brentq(balance, 0, before) if cost_rate else before
            target = net * w
            trade_values = target - old_value
            day_cost = cost_rate * trade_values.abs().sum()
            cash = before - day_cost - target.sum()
            if cash < -1e-5:
                raise RuntimeError("Tiền mặt âm sau khi cân bằng.")
            cash = max(float(cash), 0.0)
            active = target[target > 1e-9]
            holdings = active / op.reindex(active.index)

            if keep_details:
                scores = (
                    selected.set_index("ticker")["score"]
                    if not selected.empty
                    else pd.Series(dtype=float)
                )
                for ticker in all_names:
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": ticker,
                            "score": scores.get(ticker, np.nan),
                            "prior_weight": old_value[ticker] / before,
                            "target_weight": w[ticker],
                            "method": method,
                            "cash_weight": cash / net,
                            "unfilled_buy": ticker in missing_buy,
                        }
                    )
                    if abs(trade_values[ticker]) > 1e-9:
                        trades.append(
                            {
                                "date": day,
                                "signal_date": signal_day,
                                "ticker": ticker,
                                "side": "BUY" if trade_values[ticker] > 0 else "SELL",
                                "value": abs(trade_values[ticker]),
                                "open_price": op[ticker],
                                "quantity": abs(trade_values[ticker]) / op[ticker],
                                "cost": abs(trade_values[ticker]) * cost_rate,
                                "method": method,
                            }
                        )
                if not len(all_names):
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": "CASH",
                            "score": np.nan,
                            "prior_weight": 0.0,
                            "target_weight": 1.0,
                            "method": method,
                            "cash_weight": 1.0,
                            "unfilled_buy": False,
                        }
                    )
            turnover = trade_values.abs().sum() / before
        else:
            turnover = 0.0
            if blocked and keep_details:
                rebals.append(
                    {
                        "signal_date": schedule[day],
                        "execution_date": day,
                        "ticker": "BLOCKED",
                        "score": np.nan,
                        "prior_weight": np.nan,
                        "target_weight": np.nan,
                        "method": method,
                        "cash_weight": np.nan,
                        "unfilled_buy": False,
                        "reason": "Held stock volume = 0; rebalance skipped",
                    }
                )

        marks = closes.loc[day].reindex(holdings.index)
        if marks.isna().any():
            raise ValueError(
                f"Thiếu giá Close của mã đang giữ tại {day.date()}; hãy bật Forward-fill hoặc kiểm tra dữ liệu."
            )
        equity = cash + (holdings * marks).sum()
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": len(holdings),
                "blocked_rebalance": bool(blocked),
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve["equity"].pct_change(fill_method=None)
    curve.iloc[0, curve.columns.get_loc("return")] = (
        curve["equity"].iloc[0] / initial_cash - 1
    )
    peak = curve["equity"].cummax().clip(lower=initial_cash)
    curve["drawdown"] = curve["equity"] / peak - 1
    return curve, pd.DataFrame(rebals), pd.DataFrame(trades)


def calc_metrics(
    curve: pd.DataFrame, initial_cash: float, risk_free_annual: float
) -> dict:
    r = curve["return"]
    excess = r - ((1 + risk_free_annual) ** (1 / 252) - 1)
    sigma = r.std(ddof=1)
    sharpe = np.sqrt(252) * excess.mean() / sigma if sigma > 0 else np.nan
    total = curve["equity"].iloc[-1] / initial_cash - 1
    cagr = (1 + total) ** (252 / len(curve)) - 1 if len(curve) > 0 and (1 + total) > 0 else np.nan
    return {
        "Return": total,
        "CAGR": cagr,
        "Volatility": sigma * np.sqrt(252),
        "Sharpe": sharpe,
        "MaxDrawdown": curve["drawdown"].min(),
        "TotalCost": curve["cost"].sum(),
        "TotalTurnover": curve["turnover"].sum(),
        "AvgHoldings": curve["holdings"].mean(),
        "InvestedDays": int(curve["holdings"].gt(0).sum()),
        "BlockedRebalances": int(curve["blocked_rebalance"].sum()),
    }


def run_assertions(
    test_curve: pd.DataFrame,
    test_rebals: pd.DataFrame,
    test_start: pd.Timestamp,
    best_cfg: Config,
    volumes: pd.DataFrame | None,
    trade_logs: list[pd.DataFrame],
) -> list[tuple[str, bool, str]]:
    """Chạy bộ kiểm thử tính hợp lệ giống Cell 15 trong notebook."""
    checks = []
    checks.append(
        (
            "Ngày bắt đầu Test hợp lệ",
            bool(test_curve.index.min() >= test_start),
            f"min={test_curve.index.min().date()} ≥ {test_start.date()}",
        )
    )
    checks.append(
        (
            "Tiền mặt không âm",
            bool((test_curve["cash"] >= -1e-6).all()),
            f"min cash = {test_curve['cash'].min():,.2f}",
        )
    )
    checks.append(
        (
            f"Số mã nắm giữ ≤ {best_cfg.top_n}",
            bool((test_curve["holdings"] <= best_cfg.top_n).all()),
            f"max = {int(test_curve['holdings'].max())}",
        )
    )
    if not test_rebals.empty:
        checks.append(
            (
                "Không rò rỉ tương lai (signal_date < execution_date)",
                bool((test_rebals["signal_date"] < test_rebals["execution_date"]).all()),
                "Tín hiệu luôn tính trước ngày khớp lệnh",
            )
        )
        noncash = test_rebals[~test_rebals["ticker"].isin(["CASH", "BLOCKED"])]
        if not noncash.empty:
            max_w_ok = bool((noncash["target_weight"] <= best_cfg.max_weight + 1e-6).all())
            checks.append(
                (
                    f"Không vượt trần tỷ trọng ({best_cfg.max_weight:.0%})",
                    max_w_ok,
                    f"max weight = {noncash['target_weight'].max():.4f}",
                )
            )
            sums_ok = all(
                abs(group["target_weight"].sum() + group["cash_weight"].iloc[0] - 1) < 1e-6
                for _, group in noncash.groupby("execution_date")
            )
            checks.append(
                (
                    "Tổng tỷ trọng cổ phiếu + tiền mặt = 100%",
                    sums_ok,
                    "Mọi kỳ tái cân bằng đều khớp 100%",
                )
            )
    if volumes is not None:
        all_vol_ok = True
        total_trades = 0
        for logs in trade_logs:
            if not logs.empty:
                total_trades += len(logs)
                if not all(volumes.at[row.date, row.ticker] > 0 for row in logs.itertuples()):
                    all_vol_ok = False
                    break
        checks.append(
            (
                "Không khớp lệnh ngày volume = 0",
                all_vol_ok,
                f"Đã kiểm tra {total_trades} dòng lệnh giao dịch",
            )
        )
    return checks


def build_excel_bytes(res: dict) -> bytes:
    """Xuất báo cáo Excel 12 sheets hoàn toàn giống Cell 14 của notebook."""
    best_cfg = res["best_cfg"]
    config_table = pd.DataFrame(
        [
            {
                **asdict(best_cfg),
                "demo": res["is_demo"],
                "initial_cash": res["initial_cash"],
                "cost_rate": res["cost_rate"],
                "risk_free": res["risk_free"],
                "train_start": res["train_start"],
                "train_end": res["train_end"],
                "test_start": res["test_start"],
                "test_end": res["test_end"],
                "membership_history": res["has_membership"],
            }
        ]
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        res["summary"].to_excel(writer, sheet_name="Summary")
        config_table.to_excel(writer, sheet_name="Config", index=False)
        res["grid_results"].replace([np.inf, -np.inf], np.nan).to_excel(
            writer, sheet_name="Training_Grid", index=False
        )
        res["train_curve"].to_excel(writer, sheet_name="Train_Equity")
        res["test_curve"].to_excel(writer, sheet_name="Test_Equity")
        res["equal_curve"].to_excel(writer, sheet_name="Equal_Equity")
        res["test_rebals"].to_excel(writer, sheet_name="Test_Weights", index=False)
        res["test_trades"].to_excel(writer, sheet_name="Test_Trades", index=False)
        res["train_rebals"].to_excel(writer, sheet_name="Train_Weights", index=False)
        res["train_trades"].to_excel(writer, sheet_name="Train_Trades", index=False)
        res["equal_rebals"].to_excel(writer, sheet_name="Equal_Weights", index=False)
        res["equal_trades"].to_excel(writer, sheet_name="Equal_Trades", index=False)
    buf.seek(0)
    return buf.getvalue()


# ==============================================================================
# 4. HÀM HIỂN THỊ UI PHỤ TRỢ
# ==============================================================================
def render_kpi(label: str, value: str, delta: str = "", delta_type: str = "neu"):
    delta_cls = {"pos": "delta-pos", "neg": "delta-neg"}.get(delta_type, "delta-neu")
    delta_html = f'<div class="kpi-delta {delta_cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    df = summary.copy()
    return df.style.format(
        {
            "Return": "{:.2%}",
            "CAGR": "{:.2%}",
            "Volatility": "{:.2%}",
            "Sharpe": "{:.4f}",
            "MaxDrawdown": "{:.2%}",
            "TotalCost": "{:,.0f}",
            "TotalTurnover": "{:.2f}",
            "AvgHoldings": "{:.2f}",
            "InvestedDays": "{:.0f}",
            "BlockedRebalances": "{:.0f}",
        },
        na_rep="—",
    )


# ==============================================================================
# 5. GIAO DIỆN CHÍNH & SIDEBAR
# ==============================================================================
st.markdown(
    '<div class="main-title">📈 Tối ưu hóa Danh mục Đầu tư: RSI + MACD → Top N → Minimum Variance</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Sàng lọc động lượng RSI &amp; MACD, ước lượng hiệp phương sai Ledoit–Wolf, tái cân bằng hàng tháng có chi phí giao dịch &amp; kiểm định ngoài mẫu (Out-of-Sample).</div>',
    unsafe_allow_html=True,
)

default_csv_path = next((p for p in DEFAULT_CSV_CANDIDATES if p.exists()), None)

with st.sidebar:
    st.header("1. Nguồn dữ liệu")
    source_options = []
    if default_csv_path is not None:
        source_options.append(f"File mặc định ({default_csv_path.name})")
    source_options.extend(["Tải file CSV từ máy", "Dữ liệu giả lập (DEMO)"])

    data_source = st.radio("Chọn nguồn dữ liệu giá", source_options, index=0)

    uploaded_csv = None
    if data_source == "Tải file CSV từ máy":
        uploaded_csv = st.file_uploader(
            "Tải lên file CSV (OHLCV)", type=["csv"], key="price_csv"
        )
        st.caption(
            "Cần các cột: `date`, `ticker`, `open`/`close` (hoặc `adj_open`/`adj_close`), tùy chọn `volume`."
        )

    is_demo = data_source == "Dữ liệu giả lập (DEMO)"
    if default_csv_path is None and data_source != "Dữ liệu giả lập (DEMO)":
        st.info(
            "Không tìm thấy `HOSE_2020_2023.csv` trong thư mục ứng dụng. Bạn có thể tải file CSV lên hoặc chọn chế độ **DEMO**."
        )

    with st.expander("Tùy chọn đọc dữ liệu & Universe", expanded=False):
        date_fmt_label = st.selectbox(
            "Định dạng ngày",
            ["%m/%d/%Y (HOSE CSV)", "%Y-%m-%d", "%d/%m/%Y", "Tự động nhận diện"],
            index=0,
        )
        date_fmt_map = {
            "%m/%d/%Y (HOSE CSV)": "%m/%d/%Y",
            "%Y-%m-%d": "%Y-%m-%d",
            "%d/%m/%Y": "%d/%m/%Y",
            "Tự động nhận diện": "auto",
        }
        date_format = date_fmt_map[date_fmt_label]
        use_adjusted = st.checkbox(
            "Sử dụng giá điều chỉnh (adj_open / adj_close)",
            value=not is_demo,
            disabled=is_demo,
        )
        ffill_prices = st.checkbox(
            "Forward-fill giá thiếu (giống notebook)",
            value=True,
            help="Tránh lỗi thiếu giá khi đang nắm giữ cổ phiếu trong kỳ backtest.",
        )
        uploaded_membership = st.file_uploader(
            "Lịch sử thành viên Universe (tùy chọn)",
            type=["csv"],
            key="membership_csv",
            help="CSV gồm cột date, ticker; mỗi ngày là snapshot đầy đủ các mã thuộc Universe.",
        )

    st.divider()
    st.header("2. Tham số tài khoản & Kiểm định")
    initial_cash = st.number_input(
        "Vốn ban đầu (cùng đơn vị với giá)",
        min_value=1_000.0,
        max_value=1_000_000_000_000.0,
        value=1_000_000.0,
        step=100_000.0,
        format="%.0f",
    )
    cost_rate_pct = st.number_input(
        "Phí giao dịch mỗi chiều (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.15,
        step=0.05,
        format="%.2f",
    )
    cost_rate = cost_rate_pct / 100.0

    risk_free_pct = st.number_input(
        "Lãi suất phi rủi ro năm (%)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.5,
        format="%.2f",
    )
    risk_free_annual = risk_free_pct / 100.0

    train_ratio = st.slider(
        "Tỷ lệ Training (theo số tháng)",
        min_value=0.40,
        max_value=0.85,
        value=0.70,
        step=0.05,
    )

    st.divider()
    st.header("3. Cấu hình chiến lược & Tối ưu")
    top_n = st.slider("Số mã tối đa trong danh mục (Top N)", 2, 10, 5, 1)
    c_rsi1, c_rsi2 = st.columns(2)
    with c_rsi1:
        rsi_min = st.number_input("RSI tối thiểu", 0.0, 95.0, 50.0, 5.0)
    with c_rsi2:
        rsi_max = st.number_input("RSI tối đa", 5.0, 100.0, 80.0, 5.0)

    run_grid = st.checkbox(
        "Chạy Grid Search trên Training",
        value=True,
        help="Tối ưu tham số theo Sharpe sau phí trên tập Training rồi khóa lại để đánh giá trên Test.",
    )

    if run_grid:
        with st.expander("Lưới tham số Grid Search", expanded=False):
            g_rsi_period = st.multiselect(
                "Chu kỳ RSI", [7, 10, 14, 21], default=[10, 14]
            )
            g_macd_labels = st.multiselect(
                "Bộ tham số MACD (fast, slow, signal)",
                list(MACD_PRESETS.keys()),
                default=["(12, 26, 9)", "(8, 21, 5)"],
            )
            g_weight_rsi = st.multiselect(
                "Trọng số RSI (w_RSI)", [0.2, 0.3, 0.5, 0.7, 0.8], default=[0.3, 0.5, 0.7]
            )
            g_max_weight = st.multiselect(
                "Trần tỷ trọng mỗi mã (max_weight)",
                [0.20, 0.25, 0.30, 0.35, 0.40],
                default=[0.20, 0.30],
            )
            g_lookback = st.multiselect(
                "Cửa sổ hiệp phương sai (phiên)", [63, 126, 252], default=[63, 126]
            )
        base_cfg = Config(rsi_min=rsi_min, rsi_max=rsi_max, top_n=top_n)
    else:
        st.caption("Thiết lập cấu hình đơn lẻ:")
        s_rsi_period = st.slider("Chu kỳ RSI", 5, 30, 14, 1)
        s_macd_fast = st.number_input("MACD Fast", 3, 25, 12, 1)
        s_macd_slow = st.number_input("MACD Slow", 10, 60, 26, 1)
        s_macd_signal = st.number_input("MACD Signal", 3, 20, 9, 1)
        s_weight_rsi = st.slider("Trọng số RSI (w_RSI)", 0.0, 1.0, 0.5, 0.05)
        s_max_weight = st.slider("Trần tỷ trọng mỗi mã", 0.10, 1.00, 0.25, 0.05)
        s_lookback = st.selectbox("Cửa sổ hiệp phương sai (phiên)", [63, 126, 189, 252], index=1)
        base_cfg = Config(
            rsi_period=int(s_rsi_period),
            macd_fast=int(s_macd_fast),
            macd_slow=int(s_macd_slow),
            macd_signal=int(s_macd_signal),
            rsi_min=rsi_min,
            rsi_max=rsi_max,
            weight_rsi=float(s_weight_rsi),
            top_n=int(top_n),
            max_weight=float(s_max_weight),
            lookback=int(s_lookback),
        )
        g_rsi_period = [base_cfg.rsi_period]
        g_macd_labels = []
        g_weight_rsi = [base_cfg.weight_rsi]
        g_max_weight = [base_cfg.max_weight]
        g_lookback = [base_cfg.lookback]

    run_clicked = st.button(
        "🚀 Chạy tối ưu hóa & Backtest", type="primary", use_container_width=True
    )


# ==============================================================================
# 6. TẢI DỮ LIỆU & THỰC THI BACKTEST
# ==============================================================================
def load_active_raw() -> tuple[pd.DataFrame | None, bool, int, str]:
    if is_demo:
        return make_demo(), True, 0, "DEMO (giả lập 15 mã, 2017–2023)"
    if data_source == "Tải file CSV từ máy":
        if uploaded_csv is None:
            return None, False, 0, ""
        df, skipped = read_csv_bytes(uploaded_csv.getvalue())
        return df, False, skipped, uploaded_csv.name
    if default_csv_path is not None and default_csv_path.exists():
        df, skipped = read_csv_path(
            str(default_csv_path), default_csv_path.stat().st_mtime
        )
        return df, False, skipped, default_csv_path.name
    return None, False, 0, ""


raw_df, active_demo, skipped_lines, source_name = load_active_raw()

if raw_df is None:
    st.warning("Vui lòng tải file CSV dữ liệu giá ở thanh bên trái (hoặc chọn chế độ DEMO).")
    st.stop()

if rsi_min >= rsi_max:
    st.error("RSI tối thiểu phải nhỏ hơn RSI tối đa.")
    st.stop()

try:
    opens, closes, volumes, returns, data_stats = prepare_data(
        raw_df,
        None if active_demo else date_format,
        adjusted=False if active_demo else use_adjusted,
        ffill_prices=ffill_prices,
    )
except Exception as exc:
    st.error(
        f"Lỗi đọc hoặc chuẩn hóa dữ liệu: {exc}\n\n"
        "Gợi ý: Kiểm tra mục **Tùy chọn đọc dữ liệu & Universe** ở thanh bên trái (định dạng ngày / giá điều chỉnh)."
    )
    st.stop()

membership = None
if uploaded_membership is not None:
    try:
        membership = parse_membership_bytes(uploaded_membership.getvalue())
    except Exception as exc:
        st.error(f"Lỗi đọc file lịch sử thành viên Universe: {exc}")
        st.stop()

# Thanh trạng thái dữ liệu
st.markdown(
    f"""
    <div style="margin-bottom: 0.75rem;">
        <span class="badge-ok">Nguồn: {source_name}</span>
        <span class="badge-ok">{data_stats['n_tickers']} mã cổ phiếu</span>
        <span class="badge-ok">{data_stats['n_days']:,} phiên ({data_stats['start_date'].strftime('%d/%m/%Y')} → {data_stats['end_date'].strftime('%d/%m/%Y')})</span>
        {"<span class='badge-warn'>Volume = 0: " + f"{data_stats['zero_vol_count']:,} dòng</span>" if data_stats['zero_vol_count'] > 0 else ""}
        {"<span class='badge-warn'>Chưa có lịch sử thành viên (có thể có survivorship bias)</span>" if membership is None else "<span class='badge-ok'>Có lịch sử thành viên Universe</span>"}
        {"<span class='badge-warn'>Dòng CSV lỗi bị bỏ qua: " + f"{skipped_lines:,}</span>" if skipped_lines > 0 else ""}
    </div>
    """,
    unsafe_allow_html=True,
)


def execute_pipeline():
    dates = closes.index
    grid_lookbacks = g_lookback if (run_grid and g_lookback) else [base_cfg.lookback]
    warmup = max(252, base_cfg.lookback + 1, max(grid_lookbacks) + 1)
    if len(dates) < warmup + 126:
        raise ValueError(
            f"Dữ liệu quá ngắn ({len(dates)} phiên). Cần tối thiểu {warmup + 126} phiên để warm-up và kiểm định."
        )

    evaluation_dates = dates[warmup:]
    months = evaluation_dates.to_period("M").unique()
    split = int(len(months) * train_ratio)
    if not 2 <= split <= len(months) - 2:
        raise ValueError("Không đủ số tháng để chia Training / Test theo tỷ lệ đã chọn.")

    train_start = evaluation_dates[0]
    train_end = evaluation_dates[evaluation_dates.to_period("M") == months[split - 1]][-1]
    test_start = evaluation_dates[evaluation_dates.to_period("M") == months[split]][0]
    test_end = evaluation_dates[-1]

    schedule = build_schedule(dates)
    indicator_cache: dict = {}

    # Tạo danh sách cấu hình
    configs: list[Config] = [base_cfg]
    if run_grid:
        if not (g_rsi_period and g_macd_labels and g_weight_rsi and g_max_weight and g_lookback):
            raise ValueError("Vui lòng chọn ít nhất 1 giá trị cho mỗi tham số trong Grid Search.")
        macd_tuples = [MACD_PRESETS[lbl] for lbl in g_macd_labels]
        for rp, (mf, ms, msig), wr, mw, lb in itertools.product(
            g_rsi_period, macd_tuples, g_weight_rsi, g_max_weight, g_lookback
        ):
            c = replace(
                base_cfg,
                rsi_period=int(rp),
                macd_fast=int(mf),
                macd_slow=int(ms),
                macd_signal=int(msig),
                weight_rsi=float(wr),
                max_weight=float(mw),
                lookback=int(lb),
            )
            if c != base_cfg:
                configs.append(c)
    else:
        if not (0 < base_cfg.macd_fast < base_cfg.macd_slow):
            raise ValueError("Cần 0 < MACD Fast < MACD Slow.")

    progress = st.progress(0.0, text=f"Đang đánh giá {len(configs)} cấu hình trên tập Training...")
    search_rows = []
    best_cfg = None
    best_score = -np.inf

    for i, cfg in enumerate(configs, 1):
        curve, _, _ = portfolio_backtest(
            cfg,
            train_start,
            train_end,
            opens,
            closes,
            volumes,
            returns,
            schedule,
            indicator_cache,
            initial_cash,
            cost_rate,
            membership=membership,
            method="min_variance",
            keep_details=False,
        )
        m = calc_metrics(curve, initial_cash, risk_free_annual)
        score = m["Sharpe"] if m["InvestedDays"] > 0 and np.isfinite(m["Sharpe"]) else -np.inf
        search_rows.append({**asdict(cfg), **m, "objective": score})
        if score > best_score:
            best_cfg, best_score = cfg, score
        progress.progress(
            i / len(configs),
            text=f"Training {i}/{len(configs)} | Sharpe tốt nhất = {best_score:.4f}",
        )
    progress.empty()

    if best_cfg is None:
        raise RuntimeError("Không cấu hình nào có Sharpe hợp lệ trên Training.")

    grid_results = pd.DataFrame(search_rows).sort_values("objective", ascending=False)

    # Backtest chi tiết với bộ tham số đã khóa
    train_curve, train_rebals, train_trades = portfolio_backtest(
        best_cfg,
        train_start,
        train_end,
        opens,
        closes,
        volumes,
        returns,
        schedule,
        indicator_cache,
        initial_cash,
        cost_rate,
        membership=membership,
        method="min_variance",
        keep_details=True,
    )
    test_curve, test_rebals, test_trades = portfolio_backtest(
        best_cfg,
        test_start,
        test_end,
        opens,
        closes,
        volumes,
        returns,
        schedule,
        indicator_cache,
        initial_cash,
        cost_rate,
        membership=membership,
        method="min_variance",
        keep_details=True,
    )
    equal_curve, equal_rebals, equal_trades = portfolio_backtest(
        best_cfg,
        test_start,
        test_end,
        opens,
        closes,
        volumes,
        returns,
        schedule,
        indicator_cache,
        initial_cash,
        cost_rate,
        membership=membership,
        method="equal",
        keep_details=True,
    )

    summary = pd.DataFrame(
        {
            "Training Min Variance": calc_metrics(train_curve, initial_cash, risk_free_annual),
            "Test Min Variance": calc_metrics(test_curve, initial_cash, risk_free_annual),
            "Test Equal Weight": calc_metrics(equal_curve, initial_cash, risk_free_annual),
        }
    ).T

    checks = run_assertions(
        test_curve,
        test_rebals,
        test_start,
        best_cfg,
        volumes,
        [train_trades, test_trades, equal_trades],
    )

    ind_best = compute_indicators(closes, best_cfg)

    return {
        "source_name": source_name,
        "is_demo": active_demo,
        "has_membership": membership is not None,
        "initial_cash": initial_cash,
        "cost_rate": cost_rate,
        "risk_free": risk_free_annual,
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "best_cfg": best_cfg,
        "grid_results": grid_results,
        "summary": summary,
        "train_curve": train_curve,
        "train_rebals": train_rebals,
        "train_trades": train_trades,
        "test_curve": test_curve,
        "test_rebals": test_rebals,
        "test_trades": test_trades,
        "equal_curve": equal_curve,
        "equal_rebals": equal_rebals,
        "equal_trades": equal_trades,
        "checks": checks,
        "ind_best": ind_best,
        "closes": closes,
        "returns": returns,
        "membership": membership,
    }


# Tự chạy lần đầu nếu chưa có kết quả trong session_state, hoặc khi đổi nguồn dữ liệu / bấm nút
auto_run_key = (
    f"{source_name}|{active_demo}|{data_stats['raw_rows']}|"
    f"{use_adjusted}|{ffill_prices}|{membership is not None}"
)
if run_clicked or st.session_state.get("last_auto_key") != auto_run_key:
    try:
        with st.spinner("Đang thực hiện tối ưu hóa danh mục và backtest..."):
            st.session_state["result"] = execute_pipeline()
            st.session_state["last_auto_key"] = auto_run_key
    except Exception as exc:
        st.error(f"Lỗi khi chạy tối ưu hóa / backtest: {exc}")
        st.stop()

res = st.session_state.get("result")
if res is None:
    st.info("Nhấn **🚀 Chạy tối ưu hóa & Backtest** ở thanh bên trái để bắt đầu.")
    st.stop()

demo_prefix = "[DEMO] " if res["is_demo"] else ""
best_cfg: Config = res["best_cfg"]
summary: pd.DataFrame = res["summary"]
mv_m = summary.loc["Test Min Variance"]
eq_m = summary.loc["Test Equal Weight"]


# ==============================================================================
# 7. CÁC TAB HIỂN THỊ KẾT QUẢ
# ==============================================================================
tab_overview, tab_portfolio, tab_grid, tab_trades, tab_method = st.tabs(
    [
        "📊 Tổng quan & Hiệu suất",
        "🎯 Danh mục & Tín hiệu",
        "🔍 Kết quả Grid Search",
        "🧾 Giao dịch & Xuất Excel",
        "📘 Phương pháp & Lưu ý",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: TỔNG QUAN & HIỆU SUẤT
# ------------------------------------------------------------------------------
with tab_overview:
    if res["is_demo"]:
        st.warning(
            "Đang hiển thị kết quả trên **dữ liệu giả lập (DEMO)** chỉ nhằm mục đích kiểm thử kỹ thuật."
        )

    c_date1, c_date2, c_date3 = st.columns([1.2, 1.2, 2.6])
    with c_date1:
        st.info(
            f"**Training:** {res['train_start'].strftime('%d/%m/%Y')} → {res['train_end'].strftime('%d/%m/%Y')}"
        )
    with c_date2:
        st.success(
            f"**Test (OOS):** {res['test_start'].strftime('%d/%m/%Y')} → {res['test_end'].strftime('%d/%m/%Y')}"
        )
    with c_date3:
        st.markdown(
            f"**Bộ tham số khóa trước Test:** "
            f"`RSI({best_cfg.rsi_period})` | "
            f"`MACD({best_cfg.macd_fast}/{best_cfg.macd_slow}/{best_cfg.macd_signal})` | "
            f"`w_RSI={best_cfg.weight_rsi:.2f}` | "
            f"`Top {best_cfg.top_n}` | "
            f"`max_weight={best_cfg.max_weight:.0%}` | "
            f"`lookback={best_cfg.lookback}`"
        )

    # KPI Cards so sánh Test Min Variance với Test Equal Weight
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    diff_ret = mv_m["Return"] - eq_m["Return"]
    diff_cagr = mv_m["CAGR"] - eq_m["CAGR"]
    diff_vol = mv_m["Volatility"] - eq_m["Volatility"]
    diff_sharpe = mv_m["Sharpe"] - eq_m["Sharpe"]
    diff_mdd = mv_m["MaxDrawdown"] - eq_m["MaxDrawdown"]

    with k1:
        render_kpi(
            "Return (Test MV)",
            f"{mv_m['Return']:.2%}",
            f"{diff_ret:+.2%} vs EW",
            "pos" if diff_ret >= 0 else "neg",
        )
    with k2:
        render_kpi(
            "CAGR (Test MV)",
            f"{mv_m['CAGR']:.2%}",
            f"{diff_cagr:+.2%} vs EW",
            "pos" if diff_cagr >= 0 else "neg",
        )
    with k3:
        render_kpi(
            "Volatility (năm)",
            f"{mv_m['Volatility']:.2%}",
            f"{diff_vol:+.2%} vs EW",
            "pos" if diff_vol <= 0 else "neg",
        )
    with k4:
        render_kpi(
            "Sharpe (Test MV)",
            f"{mv_m['Sharpe']:.4f}",
            f"{diff_sharpe:+.4f} vs EW",
            "pos" if diff_sharpe >= 0 else "neg",
        )
    with k5:
        render_kpi(
            "Max Drawdown",
            f"{mv_m['MaxDrawdown']:.2%}",
            f"{diff_mdd:+.2%} vs EW",
            "pos" if diff_mdd >= 0 else "neg",
        )
    with k6:
        render_kpi(
            "Tổng phí giao dịch",
            f"{mv_m['TotalCost']:,.0f}",
            f"Turnover: {mv_m['TotalTurnover']:.2f}x",
            "neu",
        )

    # Biểu đồ Equity & Drawdown tương tác
    show_train_chart = st.checkbox("Hiển thị thêm đường cong giai đoạn Training", value=False)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"{demo_prefix}Đường cong giá trị tài sản — Equity (mốc 100)",
            "Sụt giảm tối đa từ đỉnh — Drawdown (%)",
        ),
    )

    test_curve = res["test_curve"]
    equal_curve = res["equal_curve"]
    train_curve = res["train_curve"]

    fig.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["equity"] / res["initial_cash"] * 100,
            name="Test Min Variance",
            line=dict(color="#2563eb", width=2.5),
            hovertemplate="%{x|%d/%m/%Y}: %{y:.2f}<extra>Test Min Variance</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["equity"] / res["initial_cash"] * 100,
            name="Test Equal Weight",
            line=dict(color="#f59e0b", width=2.0, dash="dash"),
            hovertemplate="%{x|%d/%m/%Y}: %{y:.2f}<extra>Test Equal Weight</extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["drawdown"] * 100,
            name="DD Min Variance",
            line=dict(color="#2563eb", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(37,99,235,0.12)",
            hovertemplate="%{x|%d/%m/%Y}: %{y:.2f}%<extra>DD Min Variance</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["drawdown"] * 100,
            name="DD Equal Weight",
            line=dict(color="#f59e0b", width=1.5, dash="dash"),
            hovertemplate="%{x|%d/%m/%Y}: %{y:.2f}%<extra>DD Equal Weight</extra>",
        ),
        row=2,
        col=1,
    )

    if show_train_chart:
        fig.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["equity"] / res["initial_cash"] * 100,
                name="Training Min Variance",
                line=dict(color="#10b981", width=2.0),
                hovertemplate="%{x|%d/%m/%Y}: %{y:.2f}<extra>Training Min Variance</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["drawdown"] * 100,
                name="DD Training MV",
                line=dict(color="#10b981", width=1.5),
                hovertemplate="%{x|%d/%m/%Y}: %{y:.2f}%<extra>DD Training MV</extra>",
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        height=600,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=70, b=20),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Index (100)", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    # Bảng tổng hợp chỉ tiêu
    st.subheader("Bảng tổng hợp chỉ tiêu đánh giá")
    st.dataframe(format_summary_table(summary), use_container_width=True)

    # Kiểm thử tự động
    st.subheader("Kiểm định tính hợp lệ tự động")
    all_passed = all(ok for _, ok, _ in res["checks"])
    if all_passed:
        st.success("Tất cả các bài kiểm thử cơ bản đều ĐẠT (bao gồm quy tắc không khớp ngày volume = 0).")
    else:
        st.error("Một số bài kiểm thử chưa đạt — vui lòng xem chi tiết bên dưới.")
    check_df = pd.DataFrame(
        [
            {"Kiểm tra": name, "Trạng thái": "✅ Đạt" if ok else "❌ Lỗi", "Chi tiết": detail}
            for name, ok, detail in res["checks"]
        ]
    )
    st.dataframe(check_df, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# TAB 2: DANH MỤC & TÍN HIỆU
# ------------------------------------------------------------------------------
with tab_portfolio:
    st.subheader(f"{demo_prefix}Phân bổ danh mục tại các kỳ tái cân bằng (Test)")
    test_rebals = res["test_rebals"]
    if test_rebals.empty:
        st.info("Không có kỳ tái cân bằng nào trong giai đoạn Test.")
    else:
        completed = test_rebals.loc[test_rebals["ticker"].ne("BLOCKED")].copy()
        exec_dates = sorted(completed["execution_date"].unique())
        selected_exec = st.selectbox(
            "Chọn ngày khớp lệnh tái cân bằng",
            exec_dates,
            index=len(exec_dates) - 1,
            format_func=lambda d: pd.Timestamp(d).strftime("%d/%m/%Y"),
        )
        latest = completed.loc[completed["execution_date"].eq(selected_exec)].copy()
        sig_date = pd.Timestamp(latest["signal_date"].iloc[0])
        st.caption(
            f"Ngày tín hiệu (Close): **{sig_date.strftime('%d/%m/%Y')}** → "
            f"Ngày khớp lệnh (Open): **{pd.Timestamp(selected_exec).strftime('%d/%m/%Y')}**"
        )

        # Lấy bảng phân bổ gồm cả CASH
        alloc = latest[["ticker", "target_weight"]].copy()
        if "CASH" not in alloc["ticker"].values:
            cash_w = float(latest["cash_weight"].iloc[0])
            alloc = pd.concat(
                [alloc, pd.DataFrame([{"ticker": "CASH", "target_weight": cash_w}])],
                ignore_index=True,
            )
        alloc_nonzero = alloc.loc[alloc["target_weight"] > 1e-6].sort_values(
            "target_weight", ascending=False
        )

        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            fig_bar = px.bar(
                alloc_nonzero,
                x="ticker",
                y="target_weight",
                text=alloc_nonzero["target_weight"].map(lambda v: f"{v:.1%}"),
                color="ticker",
                color_discrete_sequence=px.colors.qualitative.Set2,
                title=f"Tỷ trọng mục tiêu ({pd.Timestamp(selected_exec).strftime('%d/%m/%Y')})",
            )
            fig_bar.update_layout(
                yaxis_tickformat=".0%",
                yaxis_title="Tỷ trọng",
                xaxis_title="Mã cổ phiếu / Tiền mặt",
                showlegend=False,
                template="plotly_white",
                height=360,
            )
            fig_bar.update_traces(textposition="outside")
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_r:
            fig_pie = px.pie(
                alloc_nonzero,
                names="ticker",
                values="target_weight",
                hole=0.45,
                title="Cơ cấu danh mục",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_pie.update_traces(textposition="inside", textinfo="label+percent")
            fig_pie.update_layout(height=360, margin=dict(t=50, b=20, l=20, r=20))
            st.plotly_chart(fig_pie, use_container_width=True)

        show_cols = [
            c
            for c in ["execution_date", "ticker", "score", "prior_weight", "target_weight", "cash_weight", "unfilled_buy"]
            if c in latest.columns
        ]
        st.dataframe(
            latest[show_cols].style.format(
                {
                    "score": "{:.4f}",
                    "prior_weight": "{:.2%}",
                    "target_weight": "{:.2%}",
                    "cash_weight": "{:.2%}",
                },
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Chi tiết bảng xếp hạng toàn bộ các mã đạt điều kiện lọc RSI/MACD tại ngày tín hiệu
        st.subheader(
            f"Bảng sàng lọc & xếp hạng RSI/MACD ngày {sig_date.strftime('%d/%m/%Y')}"
        )
        screened_all = select_stocks(
            sig_date,
            best_cfg,
            res["ind_best"],
            res["closes"],
            res["returns"],
            res["membership"],
            return_all=True,
        )
        if screened_all.empty:
            st.info("Không có cổ phiếu nào đạt điều kiện lọc tại ngày tín hiệu này.")
        else:
            st.caption(
                f"Tổng số mã đạt bộ lọc (RSI ∈ [{best_cfg.rsi_min:.0f}, {best_cfg.rsi_max:.0f}], MACD Histogram > 0, đủ {best_cfg.lookback} phiên): **{len(screened_all)} mã**. "
                f"Top {best_cfg.top_n} được đưa vào bước tối ưu Minimum Variance."
            )
            screened_all = screened_all.copy()
            screened_all.insert(0, "Hạng", np.arange(1, len(screened_all) + 1))
            screened_all["Vào Top N"] = screened_all["Hạng"] <= best_cfg.top_n
            st.dataframe(
                screened_all[
                    ["Hạng", "Vào Top N", "ticker", "close", "rsi", "macd", "signal", "hist", "hist_norm", "rank_rsi", "rank_macd", "score"]
                ].style.format(
                    {
                        "close": "{:,.2f}",
                        "rsi": "{:.2f}",
                        "macd": "{:.4f}",
                        "signal": "{:.4f}",
                        "hist": "{:.4f}",
                        "hist_norm": "{:.5f}",
                        "rank_rsi": "{:.3f}",
                        "rank_macd": "{:.3f}",
                        "score": "{:.4f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    # Biểu đồ tỷ trọng tiền mặt & số mã nắm giữ theo thời gian
    st.subheader("Diễn biến số mã nắm giữ & tỷ trọng tiền mặt (Test Min Variance)")
    tc = res["test_curve"].copy()
    tc["cash_pct"] = tc["cash"] / tc["equity"] * 100
    fig_h = make_subplots(specs=[[{"secondary_y": True}]])
    fig_h.add_trace(
        go.Bar(
            x=tc.index,
            y=tc["holdings"],
            name="Số mã nắm giữ",
            marker_color="rgba(37, 99, 235, 0.35)",
        ),
        secondary_y=False,
    )
    fig_h.add_trace(
        go.Scatter(
            x=tc.index,
            y=tc["cash_pct"],
            name="Tỷ trọng tiền mặt (%)",
            line=dict(color="#dc2626", width=2),
        ),
        secondary_y=True,
    )
    fig_h.update_yaxes(title_text="Số mã", secondary_y=False, dtick=1)
    fig_h.update_yaxes(title_text="Tiền mặt (%)", secondary_y=True, range=[0, 105])
    fig_h.update_layout(
        height=340,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_h, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 3: KẾT QUẢ GRID SEARCH
# ------------------------------------------------------------------------------
with tab_grid:
    grid_df = res["grid_results"].copy()
    st.subheader(f"Kết quả đánh giá {len(grid_df)} cấu hình trên tập Training")
    st.caption(
        "Mục tiêu vòng ngoài là tối đa hóa **Sharpe Training sau phí** (loại bỏ cấu hình không có ngày đầu tư hoặc Sharpe không hữu hạn). Cấu hình đứng đầu được khóa cố định trước khi chạy Test."
    )

    valid_grid = grid_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Sharpe", "Volatility"])
    if len(valid_grid) > 1:
        col_g1, col_g2 = st.columns([1.2, 1])
        with col_g1:
            fig_sc = px.scatter(
                valid_grid,
                x="Volatility",
                y="CAGR",
                color="Sharpe",
                size=valid_grid["AvgHoldings"].fillna(0.5).clip(lower=0.5),
                color_continuous_scale="Viridis",
                hover_data=[
                    "rsi_period",
                    "macd_fast",
                    "macd_slow",
                    "macd_signal",
                    "weight_rsi",
                    "max_weight",
                    "lookback",
                    "MaxDrawdown",
                ],
                title="CAGR vs Volatility trên tập Training (màu = Sharpe)",
            )
            fig_sc.update_layout(
                xaxis_tickformat=".1%",
                yaxis_tickformat=".1%",
                template="plotly_white",
                height=380,
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        with col_g2:
            param_choice = st.selectbox(
                "Phân tích độ nhạy theo tham số",
                ["weight_rsi", "max_weight", "lookback", "rsi_period"],
                index=0,
            )
            fig_box = px.box(
                valid_grid.assign(**{param_choice: valid_grid[param_choice].astype(str)}),
                x=param_choice,
                y="Sharpe",
                points="all",
                color=param_choice,
                title=f"Phân phối Sharpe Training theo {param_choice}",
            )
            fig_box.update_layout(showlegend=False, template="plotly_white", height=320)
            st.plotly_chart(fig_box, use_container_width=True)

    st.dataframe(
        grid_df.replace([np.inf, -np.inf], np.nan).style.format(
            {
                "weight_rsi": "{:.2f}",
                "max_weight": "{:.2f}",
                "Return": "{:.2%}",
                "CAGR": "{:.2%}",
                "Volatility": "{:.2%}",
                "Sharpe": "{:.4f}",
                "MaxDrawdown": "{:.2%}",
                "TotalCost": "{:,.0f}",
                "TotalTurnover": "{:.2f}",
                "AvgHoldings": "{:.2f}",
                "objective": "{:.4f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )


# ------------------------------------------------------------------------------
# TAB 4: NHẬT KÝ GIAO DỊCH & XUẤT EXCEL
# ------------------------------------------------------------------------------
with tab_trades:
    st.subheader("Xuất báo cáo Excel đầy đủ (12 sheets)")
    st.markdown(
        "File Excel bao gồm: `Summary`, `Config`, `Training_Grid`, `Train_Equity`, `Test_Equity`, `Equal_Equity`, "
        "`Test_Weights`, `Test_Trades`, `Train_Weights`, `Train_Trades`, `Equal_Weights`, `Equal_Trades` (đồng nhất với notebook)."
    )
    excel_bytes = build_excel_bytes(res)
    st.download_button(
        label="📥 Tải xuống RSI_MACD_Portfolio_Results.xlsx",
        data=excel_bytes,
        file_name="RSI_MACD_Portfolio_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    st.divider()
    sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs(
        ["Test Weights", "Test Trades", "Train Trades", "Equal Weight Trades"]
    )
    with sub_t1:
        st.dataframe(res["test_rebals"], use_container_width=True, hide_index=True)
    with sub_t2:
        st.dataframe(res["test_trades"], use_container_width=True, hide_index=True)
    with sub_t3:
        st.dataframe(res["train_trades"], use_container_width=True, hide_index=True)
    with sub_t4:
        st.dataframe(res["equal_trades"], use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# TAB 5: PHƯƠNG PHÁP & LƯU Ý
# ------------------------------------------------------------------------------
with tab_method:
    st.markdown(
        """
        ### Luồng xử lý chiến lược
        1. **Dữ liệu giá** (`date`, `ticker`, `adj_open`/`adj_close` hoặc `open`/`close`, tùy chọn `volume`).
        2. **Chỉ báo kỹ thuật (chỉ dùng dữ liệu tới ngày T):**
           - **RSI (Wilder EWM, α = 1/n):** theo động lượng, không phải mua quá bán (`RSI ∈ [rsi_min, rsi_max]`, mặc định 50–80).
           - **MACD Histogram chuẩn hóa:** `(EMA_fast - EMA_slow - Signal) / Close`, yêu cầu `Histogram > 0`.
        3. **Chấm điểm & chọn Top N:**
           - Xếp hạng percentile rank của `RSI` và `MACD Histogram / Close` trên các mã đủ lịch sử lợi suất `lookback`.
           - `Score = w_RSI × Rank_RSI + (1 - w_RSI) × Rank_MACD`. Chọn tối đa N mã (mặc định 5).
        4. **Tối ưu Minimum Variance có giới hạn tỷ trọng:**
           - Tối thiểu hóa phương sai danh mục $w^\\top \\Sigma w$ với ma trận hiệp phương sai ước lượng **Ledoit–Wolf (shrinkage)**.
           - Không bán khống, mỗi mã tối đa `max_weight` tại thời điểm tái cân bằng.
           - Tổng tỷ trọng cổ phiếu = $\\min(1, N \\times \\text{max\\_weight})$; phần còn lại giữ bằng tiền mặt không sinh lãi.
        5. **Mô phỏng khớp lệnh & chi phí giao dịch:**
           - Tín hiệu tính trên giá **Close** phiên cuối tháng (T); khớp tại giá **Open** phiên giao dịch tiếp theo (T+1).
           - Giải phương trình tài khoản sau phí bằng `brentq`: $E_{net} = E_{before} - c \\sum |E_{net} w_i - V^{old}_i|$.
           - **Quy tắc bảo thủ cho phiên `volume = 0`:** Nếu mã đang nắm giữ có `volume = 0` vào ngày tái cân bằng, hoãn toàn bộ lần tái cân bằng sang tháng tiếp theo; nếu mã mua mới có `volume = 0` hoặc thiếu giá Open, giữ phần vốn tương ứng bằng tiền mặt.
        6. **Đánh giá ngoài mẫu (Out-of-Sample):**
           - Grid Search chọn tham số tối ưu theo **Sharpe Training sau phí**, khóa cứng tham số trước khi chạy **Test** và đối chứng với **Equal Weight** trên cùng bộ lọc Top N.

        ### Giới hạn & Khuyến cáo
        - Mô phỏng số lượng cổ phiếu phân số và giá điều chỉnh; chưa mô phỏng lô giao dịch, bước giá, trần/sàn, thuế cổ tức/chuyển nhượng riêng, chu kỳ thanh toán T+.
        - Nếu không cung cấp file lịch sử thành viên Universe, kết quả có thể chịu ảnh hưởng của **survivorship bias**.
        - **Kết quả nghiên cứu/giả lập không phải là khuyến nghị hay tín hiệu đầu tư.**
        """
    )
