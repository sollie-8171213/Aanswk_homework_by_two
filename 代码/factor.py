# -*- coding: utf-8 -*-
"""开源证券《形态识别：均线的收敛与发散》因子复刻。

实现 PCF（价格收敛）、VCF（成交量收敛）、ACF（成交额收敛）三个因子，
以及股票池过滤与截面预处理（MAD 缩尾、Z-score、行业市值中性化）。

数据目录：../数据/（课程面板 12 个 CSV + is_st + benchmark_csi300）
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "数据"

# 研报：当日收盘价 + 5/10/20/60/120 日，共 6 条均线；ma1 就是当日价本身
WINDOWS = (1, 5, 10, 20, 60, 120)
MIN_LISTED_DAYS = 250  # 剔除上市不满一年


# ---------------------------------------------------------------- 读数据
def _read(name: str) -> pd.DataFrame:
    """读 字段_sh.csv + 字段_sz.csv，去重日期后按列拼接。"""
    parts = []
    for mkt in ("sh", "sz"):
        df = pd.read_csv(DATA / f"{name}_{mkt}.csv", index_col=0)
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[~df.index.isna()].astype("float32").sort_index()
        parts.append(df[~df.index.duplicated(keep="last")])
    out = pd.concat(parts, axis=1)
    return out.loc[:, ~out.columns.duplicated()]


def load_industry() -> pd.Series:
    """股票 -> 一级行业名称（时点快照）。"""
    info = pd.read_csv(DATA / "stk_company_info.csv", dtype=str)
    info = info.dropna(subset=["ts_code", "l1_name"]).drop_duplicates("ts_code")
    return info.set_index("ts_code")["l1_name"].rename("industry")


def load_benchmark(name: str = "benchmark_csi300") -> pd.DataFrame:
    df = pd.read_csv(DATA / f"{name}.csv", index_col=0, parse_dates=True)
    return df.sort_index()


# ---------------------------------------------------------------- 股票池
def _listed_mask(price: pd.DataFrame, min_days: int = MIN_LISTED_DAYS) -> pd.DataFrame:
    """上市满 min_days 个交易日才可入选。

    样本首日就有数据的股票，视为早已上市（数据从 2020 年才开始，无法回溯更早）；
    首日之后才出现的股票，从它首次出现的那天起算 250 个交易日。
    """
    valid = np.isfinite(price.to_numpy())
    has_any = valid.any(axis=0)
    first = valid.argmax(axis=0)
    day = np.arange(len(price))[:, None]
    already_listed = first == 0
    ok = has_any & (already_listed | (day >= first + min_days))
    return pd.DataFrame(ok, index=price.index, columns=price.columns)


# ---------------------------------------------------------------- 因子
def convergence_factor(x: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    """同一股票内部 6 条均线的标准差，取 -log(1+std)。

    std 沿"均线"这一维算，不是横截面股票之间。6 条必须全部有效才出值。
    """
    arr = np.empty((len(windows),) + x.shape, dtype=np.float32)
    raw = x.to_numpy(dtype=np.float32)
    for i, k in enumerate(windows):
        if k == 1:
            arr[i] = raw
        else:
            arr[i] = x.rolling(k, min_periods=k).mean().to_numpy(dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cnt = np.isfinite(arr).sum(axis=0)
        std = np.nanstd(arr, axis=0)      # 这 6 个值的离散度
    std = np.where(cnt == len(windows), std, np.nan).astype(np.float32)

    with np.errstate(invalid="ignore", divide="ignore"):
        fac = -np.log1p(std).astype(np.float32)   # 收敛 -> std 小 -> 因子值大
    return pd.DataFrame(fac, index=x.index, columns=x.columns)


def build_all(start: str = "2020-01-01", end: str = "2025-12-31") -> dict:
    """读数据、算三个因子、给出股票池。"""
    close = _read("close")
    adj = _read("adj_factor").reindex_like(close)
    vol = _read("vol").reindex_like(close)
    mv = _read("total_mv").reindex_like(close)
    st = _read("is_st").reindex_like(close)

    close = close.loc[start:end]
    adj, vol, mv, st = (d.loc[start:end] for d in (adj, vol, mv, st))

    price = (close * adj).astype(np.float32)          # 后复权价，算均线/收益
    amount = (close * vol * 100.0).astype(np.float32)  # 成交额（元），不复权 close

    tradable = ((vol > 0) & price.notna() & (price > 0)).to_numpy()
    listed = _listed_mask(price).to_numpy()
    not_st = ~(st == 1).to_numpy()

    universe = pd.DataFrame(tradable & listed & not_st,
                            index=price.index, columns=price.columns)

    factors = {
        "PCF": convergence_factor(price),
        "VCF": convergence_factor(vol),
        "ACF": convergence_factor(amount),
    }
    return {
        "price": price,
        "vol": vol,
        "amount": amount,
        "total_mv": mv,
        "factors": factors,
        "universe": universe,
        "industry": load_industry(),
    }


# ---------------------------------------------------------------- 截面处理
def mad_winsorize(s: pd.Series, n: float = 3.0) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    if mad > 0:
        half = n * 1.4826 * mad
        s = s.clip(med - half, med + half)
    return s


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std()
    return (s - s.mean()) / sd if sd and sd > 0 else s * 0.0


def neutralize(fac: pd.Series, mv: pd.Series, industry: pd.Series) -> pd.Series:
    """factor ~ 行业哑变量 + ln(总市值)，取残差。"""
    df = pd.DataFrame({"f": fac, "mv": mv}).join(industry)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 100:
        return pd.Series(index=df.index, dtype=float)

    y = df["f"].to_numpy(dtype=float)
    ind = pd.get_dummies(df["industry"], drop_first=True).to_numpy(dtype=float)
    logmv = np.log(df["mv"].to_numpy(dtype=float)).reshape(-1, 1)
    X = np.column_stack([np.ones(len(df)), logmv, ind])

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return pd.Series(resid, index=df.index)


def cross_section(fac: pd.Series, mv: pd.Series, industry: pd.Series,
                  neutral: bool = True) -> pd.Series:
    """MAD 缩尾 -> Z-score ->（可选）行业市值中性化 -> 再 Z-score。"""
    s = zscore(mad_winsorize(fac.dropna()))
    if neutral:
        s = neutralize(s, mv, industry)
        s = zscore(s.dropna())
    return s
