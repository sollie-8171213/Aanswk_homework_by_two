"""创新⑥ 均线数量敏感性 与 创新③ TRCF 换手率收敛代理因子

运行：python 补充实验.py
依赖：同目录 factor.py + ../数据/ 下的行情面板；输出写入 ../结果/表/ 下两份 CSV。
口径与 周度复刻.py 完全一致（同股票池、同周历、同信号时滞、MAD→Z→行业市值中性化→Z）。
"""
import os
import sys
from pathlib import Path

for _e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_e] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import factor  # noqa: E402

factor.DATA = ROOT / "数据"
RESULT = ROOT / "结果" / "表"

# 最少 2 条 → 3 条（跨期等距）→ 6 条全用
CONFIGS = {
    "2条": (1, 120),
    "3条": (1, 20, 120),
    "6条": (1, 5, 10, 20, 60, 120),
}


def main():
    cal = pd.read_csv(RESULT / "周度账本.csv", usecols=["期末", "信号", "调仓"],
                      parse_dates=["期末", "信号", "调仓"])
    signals = cal["信号"].tolist()

    d = factor.build_all()
    price, amount, mv, vol = d["price"], d["amount"], d["total_mv"], d["vol"]
    pb = factor._read("pb").reindex_like(price)
    industry = d["industry"]
    tradable = price.gt(0) & vol.gt(0)
    mark = price.where(price.gt(0)).ffill()

    # ① 三档均线数量（成交额收敛）
    panels = {n: factor.convergence_factor(amount, w).loc[signals]
              for n, w in CONFIGS.items()}

    # ② TRCF 代理：T = amount / (total_mv × 1e4)，先剔非正与非有限值
    valid = amount.gt(0) & mv.gt(0) & np.isfinite(amount) & np.isfinite(mv)
    turnover = amount.where(valid) / (mv.where(valid) * 1e4)
    panels["TRCF_proxy"] = factor.convergence_factor(turnover).loc[signals]

    rows = {k: [] for k in panels}
    for end, start, signal in cal[["期末", "调仓", "信号"]].itertuples(index=False, name=None):
        base = d["universe"].loc[signal] & mv.loc[signal].gt(0) & pb.loc[signal].gt(0)
        base &= price.columns.isin(industry.index)
        for p in d["factors"].values():
            base &= p.loc[signal].notna()
        ids = price.columns[base]
        size = mv.loc[signal, ids]
        r = (mark.loc[end, ids].astype(float) / mark.loc[start, ids] - 1).where(tradable.loc[start, ids])
        for name, panel in panels.items():
            raw = factor.cross_section(panel.loc[signal, ids], size, industry, False)
            clean = factor.zscore(factor.neutralize(raw, size, industry))
            rows[name].append((raw.corr(r, method="spearman"),
                               clean.corr(r, method="spearman")))

    weekly = {n: pd.DataFrame(v, index=cal["期末"], columns=["原始", "中性化"])
              for n, v in rows.items()}

    def summary(name):
        out = {}
        for m in ("原始", "中性化"):
            s = weekly[name][m].dropna()
            out[f"RankIC均值_{m}"] = s.mean()
            out[f"ICIR_{m}"] = s.mean() / s.std()
        out["IC正值比例_中性化"] = (weekly[name]["中性化"].dropna() > 0).mean()
        return out

    a = pd.DataFrame([{"配置": n, "均线条数": len(CONFIGS[n]), **summary(n)} for n in CONFIGS])
    b = pd.DataFrame([{"因子": "ACF", **summary("6条")},
                      {"因子": "TRCF_proxy", **summary("TRCF_proxy")}])
    a.to_csv(RESULT / "均线数量敏感性.csv", index=False, encoding="utf-8-sig")
    b.to_csv(RESULT / "TRCF代理对比.csv", index=False, encoding="utf-8-sig")

    with pd.option_context("display.float_format", "{:.6f}".format):
        print(a.to_string(index=False))
        print()
        print(b.to_string(index=False))
    print("\n周 RankIC 序列相关(ACF vs TRCF_proxy):",
          {m: round(float(weekly["6条"][m].corr(weekly["TRCF_proxy"][m])), 4)
           for m in ("原始", "中性化")})


if __name__ == "__main__":
    main()
