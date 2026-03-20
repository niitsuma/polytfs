#!/usr/bin/env python3
"""Public-friendly threshold evaluation script.

- Does NOT use tradedbread or private credentials.
- Loads OHLCV from local .pkl files in codepub/ by default.
- If a .pkl is missing, it can optionally fetch data from yfinance.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import optuna
import pandas as pd
import pytz
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


def _default_symbol_list() -> List[str]:
    # Same universe as the original experiment script.
    return [
        "AAPL", "MSFT", "BAC",
        # "NVDA", "AMZN", "GOOGL", "AVGO", "TSLA", "WMT", "ASML",
        "MU",
        #"COST", "NFLX", "AMD", "PLTR", "CSCO", "LRCX", "AMAT", "TMUS", "LIN",
        # "PEP", "INTC", "AMGN", "TXN", "KLAC", "GILD", "ISRG", "ADI", "SHOP", "HON",
        # "QCOM", "PDD", "BKNG", "VRTX", "PANW", "CMCSA", "SBUX", "ADBE", "INTU", "MELI",
        # "CRWD", "WDC", "MAR", "STX", "ADP", "SNPS", "REGN", "MNST", "CDNS", "CTAS",
        # "ORLY", "CSX", "ABNB", "DASH", "MDLZ", "AEP", "PCAR", "MRVL", "ROST", "BKR",
        # "FTNT", "MPWR", "NXPI", "FAST", "IDXX", "EA", "FANG", "EXC", "XEL", "ADSK",
        # "CCEP", "ALNY", "MSTR", "ODFL", "MCHP", "DDOG", "KDP", "PYPL", "TTWO", "WDAY",
        # "ROP", "CPRT", "INSM", "AXON", "PAYX", "CTSH", "CHTR", "KHC", "DXCM", "ZS",
        # "VRSK", "CSGP", "TEAM", "SPY", "QQQ", "DIA",
        "GLD",
        #"SLV",
        "SOXL",
    ]


def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    out = df.rename(columns=rename_map).copy()

    for col in ["Dividends", "Stock Splits"]:
        if col in out.columns:
            out = out.drop(columns=[col])

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise KeyError(f"Missing OHLCV columns: {missing}")

    out = out[required]
    out.index = pd.to_datetime(out.index, utc=True)
    out = out.sort_index()
    return out


def _load_symbol_df(
    *,
    sym: str,
    data_dir: Path,
    source: str,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
) -> pd.DataFrame:
    pkl_path = data_dir / f"{sym}.pkl"

    use_pkl = source in {"auto", "pkl"} and pkl_path.exists()
    if use_pkl:
        df = pd.read_pickle(pkl_path)
        df = _normalize_ohlcv_columns(df)
    elif source in {"auto", "yfinance"}:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance is required when source is 'yfinance' or when .pkl is missing in 'auto' mode. "
                "Install with: pip install yfinance"
            ) from exc

        # yfinance end date is exclusive; keep one extra day margin.
        dl = yf.download(
            sym,
            start=start_utc.strftime("%Y-%m-%d"),
            end=(end_utc + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
        if dl is None or dl.empty:
            raise ValueError(f"No data fetched from yfinance for {sym}")
        df = _normalize_ohlcv_columns(dl)
    else:
        raise ValueError(f"No local pkl found for {sym}: {pkl_path}")

    df = df[(df.index > start_utc) & (df.index < end_utc)]
    df = df.dropna()
    if df.empty:
        raise ValueError(f"No usable rows for {sym} after filtering ({start_utc} - {end_utc}).")
    return df


def sharpe_ratio(daily_returns: np.ndarray, periods_per_year: int = 252) -> float:
    daily_returns = np.asarray(daily_returns, dtype=np.float64)
    daily_returns = daily_returns[np.isfinite(daily_returns)]
    if daily_returns.size < 2:
        return 0.0
    mu = daily_returns.mean()
    sd = daily_returns.std(ddof=1)
    if sd == 0.0:
        return 0.0
    return float(mu / sd * math.sqrt(periods_per_year))


def _feature_base_series(*, df: pd.DataFrame, ohlcmode: str, var_name: str) -> pd.Series:
    if var_name == "volume":
        return df["volume"].astype(np.float64)
    if var_name == "close":
        return df["close"].astype(np.float64)

    if ohlcmode == "cdelta":
        if var_name == "openc":
            return (df["open"] - df["close"]).astype(np.float64)
        if var_name == "highc":
            return (df["high"] - df["close"]).astype(np.float64)
        if var_name == "lowc":
            return (df["low"] - df["close"]).astype(np.float64)

    raise ValueError(f"Unsupported feature base var: ohlcmode={ohlcmode}, var={var_name}")


def _parse_ma_term(*, df: pd.DataFrame, term: str, ohlcmode: str) -> pd.Series:
    # term format example: "2@openc^1" or "1@highc^1 lowc^1"
    m = term.strip().split("@", 1)
    if len(m) != 2:
        raise ValueError(f"Invalid MA term format: {term}")
    w = int(m[0])
    rhs = m[1].strip()
    if not rhs:
        raise ValueError(f"Empty MA expression in term: {term}")

    prod = pd.Series(1.0, index=df.index, dtype=np.float64)
    for tok in rhs.split():
        mm = tok.split("^", 1)
        if len(mm) != 2:
            raise ValueError(f"Invalid token in MA term: {tok} (from {term})")
        var_name = mm[0]
        exp = int(mm[1])
        base = _feature_base_series(df=df, ohlcmode=ohlcmode, var_name=var_name)
        prod = prod * (base ** exp)

    return prod.rolling(window=w, min_periods=w).mean()


def _build_selected_feature_df(
    *,
    df_raw: pd.DataFrame,
    selected_feature_names: List[str],
    ohlcmode: str,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df_raw.index)
    for feat in selected_feature_names:
        parts = [p.strip() for p in str(feat).split("*") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid feature name: {feat}")
        val = pd.Series(1.0, index=df_raw.index, dtype=np.float64)
        for p in parts:
            val = val * _parse_ma_term(df=df_raw, term=p, ohlcmode=ohlcmode)
        out[str(feat)] = val
    return out


def evaluate_threshold_with_timeseries_split(
    *,
    df_raw: pd.DataFrame,
    ohlcmode: str,
    selected_feature_names: List[str],
    model_type: str = "linear",
    test_rate: float = 0.2,
    n_splits: int = 5,
    fee_oneway: float = 0.0005,
    threshold_low: float = -1.0,
    threshold_high: float = 1.0,
    trials_per_split: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    if not (0.0 < float(test_rate) < 1.0):
        raise ValueError(f"test_rate must be in (0,1), got {test_rate}")
    if model_type not in {"linear", "logistic"}:
        raise ValueError(f"model_type must be 'linear' or 'logistic', got {model_type}")

    df_feat = _build_selected_feature_df(
        df_raw=df_raw,
        selected_feature_names=selected_feature_names,
        ohlcmode=ohlcmode,
    )
    df_feat = df_feat.ffill().bfill()

    raw_close = df_raw["close"].reindex(df_feat.index)
    raw_close_next = df_raw["close"].shift(-1).reindex(df_feat.index)
    ret_next = (raw_close_next / raw_close - 1.0).to_numpy(dtype=np.float64)
    valid = np.isfinite(ret_next)

    X_all = df_feat[selected_feature_names].to_numpy(dtype=np.float64)
    y_all = (ret_next > 0.0).astype(np.float64)

    n = int(len(df_feat))
    n_test = max(1, int(round(n * float(test_rate))))
    split_idx = max(1, n - n_test)

    train_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    train_mask[:split_idx] = True
    test_mask[split_idx:] = True

    train_mask &= valid
    test_mask &= valid

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    if len(train_idx) < max(20, n_splits + 1):
        raise ValueError(f"Not enough train samples after split/valid filtering: {len(train_idx)}")
    if len(test_idx) == 0:
        raise ValueError("No test samples after split/valid filtering.")

    def _count_trades(pos: np.ndarray, *, init_pos: float = 0.0) -> int:
        pos = np.asarray(pos, dtype=np.float64)
        if pos.size == 0:
            return 0
        prev = np.r_[np.array([init_pos], dtype=np.float64), pos[:-1]]
        return int(np.count_nonzero(np.abs(pos - prev) > 0.0))

    def _net_strategy_returns(
        *,
        ret: np.ndarray,
        pos: np.ndarray,
        fee_oneway: float,
        init_pos: float = 0.0,
    ) -> np.ndarray:
        if len(ret) != len(pos):
            raise ValueError(f"len(ret)={len(ret)} != len(pos)={len(pos)}")
        if len(ret) == 0:
            return ret.copy()
        prev = np.r_[np.array([init_pos], dtype=np.float64), pos[:-1].astype(np.float64)]
        turnover = np.abs(pos.astype(np.float64) - prev)
        costs = fee_oneway * turnover
        return ret.astype(np.float64) * pos.astype(np.float64) - costs

    tscv = TimeSeriesSplit(n_splits=int(n_splits))
    oof_pred = np.full(len(train_idx), np.nan, dtype=np.float64)
    fold_stats: List[Dict[str, Any]] = []

    for fold_idx, (tr_i, va_i) in enumerate(tscv.split(train_idx)):
        gtr = train_idx[tr_i]
        gva = train_idx[va_i]

        X_tr = X_all[gtr]
        y_tr = y_all[gtr]
        X_va = X_all[gva]

        scaler_X = StandardScaler()
        X_tr_s = scaler_X.fit_transform(X_tr)
        X_va_s = scaler_X.transform(X_va)

        if model_type == "linear":
            model = LinearRegression()
            model.fit(X_tr_s, y_tr)
            yhat_va = model.predict(X_va_s)
            nonzero = int(np.sum(np.asarray(model.coef_) != 0))
        else:
            model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=int(seed))
            model.fit(X_tr_s, y_tr.astype(np.int32))
            yhat_va = model.predict_proba(X_va_s)[:, 1]
            nonzero = int(np.sum(np.asarray(model.coef_) != 0))

        oof_pred[va_i] = yhat_va
        fold_stats.append(
            {
                "split_idx": int(fold_idx),
                "n_train": int(len(gtr)),
                "n_val": int(len(gva)),
                "model_intercept": float(np.asarray(model.intercept_).ravel()[0]),
                "model_n_nonzero_coef": nonzero,
            }
        )

    oof_ok = np.isfinite(oof_pred)
    if not np.any(oof_ok):
        raise RuntimeError("No OOF predictions were produced by TimeSeriesSplit.")

    yhat_oof = oof_pred[oof_ok]
    ret_oof = ret_next[train_idx][oof_ok]

    def objective(trial: optuna.Trial) -> float:
        thr = trial.suggest_float("threshold", float(threshold_low), float(threshold_high))
        pos = (yhat_oof >= thr).astype(np.float64)
        strat_net = _net_strategy_returns(ret=ret_oof, pos=pos, fee_oneway=float(fee_oneway))
        v = sharpe_ratio(strat_net)
        trial.set_user_attr("oof_position_rate", float(np.mean(pos)))
        trial.set_user_attr("oof_n_trades", int(_count_trades(pos)))
        trial.set_user_attr("oof_sharpe", float(v))
        return float(v)

    sampler = optuna.samplers.TPESampler(seed=int(seed))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=int(trials_per_split), show_progress_bar=False)
    best_thr = float(study.best_params["threshold"])

    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    X_test = X_all[test_idx]

    scaler_X = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s = scaler_X.transform(X_test)

    if model_type == "linear":
        model = LinearRegression()
        model.fit(X_train_s, y_train)
        yhat_test = model.predict(X_test_s)
        yhat_train = model.predict(X_train_s)
    else:
        model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=int(seed))
        model.fit(X_train_s, y_train.astype(np.int32))
        yhat_test = model.predict_proba(X_test_s)[:, 1]
        yhat_train = model.predict_proba(X_train_s)[:, 1]

    pos_test = (yhat_test >= best_thr).astype(np.float64)
    strat_test_net = _net_strategy_returns(ret=ret_next[test_idx], pos=pos_test, fee_oneway=float(fee_oneway))

    pos_train = (yhat_train >= best_thr).astype(np.float64)
    strat_train_net = _net_strategy_returns(ret=ret_next[train_idx], pos=pos_train, fee_oneway=float(fee_oneway))

    out: Dict[str, Any] = {
        "n_total": int(n),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "model_type": str(model_type),
        "test_rate": float(test_rate),
        "n_features": int(len(selected_feature_names)),
        "selected_feature_names": list(selected_feature_names),
        "search": {
            "n_splits": int(n_splits),
            "trials": int(trials_per_split),
            "threshold_low": float(threshold_low),
            "threshold_high": float(threshold_high),
            "fee_oneway": float(fee_oneway),
        },
        "best": {
            "threshold": best_thr,
            "oof_sharpe": float(study.best_value),
            "oof_user_attrs": dict(study.best_trial.user_attrs),
        },
        "final_train": {
            "train_sharpe": float(sharpe_ratio(strat_train_net)),
            "train_sharpe_buyhold": float(sharpe_ratio(ret_next[train_idx])),
            "train_position_rate": float(np.mean(pos_train)),
            "train_n_trades": int(_count_trades(pos_train)),
        },
        "final_test": {
            "test_sharpe": float(sharpe_ratio(strat_test_net)),
            "test_sharpe_buyhold": float(sharpe_ratio(ret_next[test_idx])),
            "test_position_rate": float(np.mean(pos_test)),
            "test_n_trades": int(_count_trades(pos_test)),
        },
        "model": {
            "intercept": float(np.asarray(model.intercept_).ravel()[0]),
            "n_nonzero_coef": int(np.sum(np.asarray(model.coef_) != 0)),
        },
        "model_export": {
            "model_type": str(model_type),
            "ohlcmode": str(ohlcmode),
            "feature_names": list(selected_feature_names),
            "coef": np.asarray(model.coef_, dtype=np.float64).ravel().tolist(),
            "intercept": float(np.asarray(model.intercept_).ravel()[0]),
            "scaler_mean": np.asarray(scaler_X.mean_, dtype=np.float64).ravel().tolist(),
            "scaler_scale": np.asarray(scaler_X.scale_, dtype=np.float64).ravel().tolist(),
        },
        "folds": fold_stats,
    }

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Public threshold evaluation (pkl/yfinance)")
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent), help="Directory for *.pkl")
    ap.add_argument("--source", choices=["auto", "pkl", "yfinance"], default="auto")
    ap.add_argument("--symbols", default=",".join(_default_symbol_list()), help="Comma-separated symbols")
    ap.add_argument("--start", default="2021-03-01")
    ap.add_argument("--end", default="2026-03-01")
    ap.add_argument("--model-type", choices=["linear", "logistic"], default="linear")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--fee-oneway", type=float, default=0.0005)
    ap.add_argument("--threshold-low", type=float, default=-1.0)
    ap.add_argument("--threshold-high", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir).resolve()

    utc = pytz.UTC
    start_utc = pd.Timestamp(args.start, tz=utc)
    end_utc = pd.Timestamp(args.end, tz=utc)

    selected_features = [
        "2@volume^1",
        "1@openc^1",
        "1@highc^1 lowc^1",
        "2@openc^1*2@volume^1",
        "1@lowc^1*2@volume^1",
    ]

    ohlcmode = "cdelta"
    # Kept for naming consistency with the original experiment setup.
    window_max = 2
    degree = 2

    syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
    results_by_symbol: Dict[str, Any] = {}

    for sym in syms:
        print(f"[INFO] Processing {sym}")
        try:
            df_raw = _load_symbol_df(
                sym=sym,
                data_dir=data_dir,
                source=args.source,
                start_utc=start_utc,
                end_utc=end_utc,
            )

            result = evaluate_threshold_with_timeseries_split(
                df_raw=df_raw,
                ohlcmode=ohlcmode,
                selected_feature_names=selected_features,
                model_type=args.model_type,
                n_splits=args.n_splits,
                fee_oneway=args.fee_oneway,
                threshold_low=args.threshold_low,
                threshold_high=args.threshold_high,
                trials_per_split=args.trials,
                seed=args.seed,
            )
            results_by_symbol[sym] = result
        except Exception as exc:
            print(f"[WARN] Skipping {sym}: {exc}")

    if args.out:
        out_path = Path(args.out).resolve()
    else:
        out_path = script_dir / f"test_evaluate_threshold_{args.model_type}.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results_by_symbol, f, indent=2, ensure_ascii=False)

    print(f"[DONE] wrote {out_path}")
    print(f"[DONE] symbols_succeeded={len(results_by_symbol)} / requested={len(syms)}")


if __name__ == "__main__":
    main()
