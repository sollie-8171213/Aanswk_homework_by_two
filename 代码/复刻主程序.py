"""主回测：因子构造 → 周度 RankIC → Size+BP 基准与研究模型 → 绩效与增量检验 → 4 张图。

运行：python 复刻主程序.py（数据放在 ../数据/）
"""
from pathlib import Path
import os
import sys

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent          # 代码/
ROOT = HERE.parent                              # 仓库根目录
sys.path.insert(0, str(HERE))
import factor
factor.DATA = ROOT / "数据"
RESULT = ROOT / "结果" / "表"
FIGDIR = ROOT / "结果" / "图"
RESULT.mkdir(parents=True, exist_ok=True)
FIGDIR.mkdir(parents=True, exist_ok=True)
FEE = 0.001


def execute(old, target, tradable, ret):
    """账本以调仓前净资产为 1；停牌持仓冻结，无法买入的目标份额留现金。"""
    frozen = old.where(~tradable, 0.)
    # 可交易目标的资金上限扣除冻结仓位；费用与实际成交金额联立。
    desired = target.where(tradable, 0.)
    budget = 1 - frozen.sum()
    cost = 0.
    for _ in range(8):
        scale = min(1-cost, (budget-cost)/desired.sum()) if desired.sum() else 0.
        allocation = frozen + desired * max(0., scale)
        turnover = (allocation-old).abs().sum()
        cost = turnover*FEE
    net = allocation.dot(ret)-cost
    cash = 1-cost-allocation.sum()
    assert cash >= -1e-8 and net > -1
    return allocation*(1+ret)/(1+net), net, turnover, cost


def groups(score, returns):
    labels = pd.qcut(score.rank(method="first"), 5, labels=False)
    return returns.groupby(labels).mean().to_numpy()


def stats(r):
    nav = np.r_[1., (1+r).cumprod()]
    return [nav[-1]**(52/len(r))-1, r.std()*np.sqrt(52),
            r.mean()/r.std()*np.sqrt(52), (1-nav/np.maximum.accumulate(nav)).max()]


def save(frame, name):
    frame.to_csv(RESULT / (name+".csv"), encoding="utf-8-sig")


def run():
    d = factor.build_all()
    price, vol, mv = (d[k] for k in ("price","vol","total_mv"))
    pb = factor._read("pb").reindex_like(price)
    # 成交额字段（amount_*.csv）只用于第 4.5 节的交叉核验；缺失时自动跳过，不影响其它结果。
    HAS_AMOUNT = (os.environ.get("SKIP_AMOUNT") != "1"
                  and (factor.DATA / "amount_sz.csv").exists())
    if HAS_AMOUNT:
        amount = factor._read("amount").reindex_like(price)
        ratios = (d["amount"].iloc[::20] / amount.iloc[::20].where(amount.iloc[::20] > 0)).stack()
        print("代理元/金额字段中位数", ratios.median(), flush=True)
        amount_factor = factor.convergence_factor(amount * 1000)
    else:
        amount_factor = None
        print("提示：未找到 amount_sh.csv / amount_sz.csv，跳过第 4.5 节成交额字段交叉核验，其余结果不受影响。", flush=True)
    mark = price.where(price > 0).ffill()
    tradable = price.gt(0) & vol.gt(0)
    index = pd.read_csv(ROOT/"数据"/"benchmark_csi300.csv",index_col=0,parse_dates=True)["close"]
    dates = price.index[price.index.year>=2021]
    dates = pd.Series(dates,index=dates).groupby(dates.to_period("W-FRI")).last().tolist()
    assert index.reindex(dates).notna().all() and index.index.is_unique
    stocks = price.columns
    positions = {k:pd.Series(0.,index=stocks) for k in ["基准","研究"]}
    week_rows, ic_rows, group_rows, layer_rows, sample_rows = [], [], [], [], []
    for start,end in zip(dates,dates[1:]):
        signal = price.index[price.index.get_loc(start)-1]
        valid = d["universe"].loc[signal] & mv.loc[signal].gt(0) & pb.loc[signal].gt(0)
        common = valid & stocks.isin(d["industry"].index)
        for panel in d["factors"].values():
            common &= panel.loc[signal].notna()
        ids = stocks[common]
        size = mv.loc[signal,ids]
        z = lambda x: factor.cross_section(x,size,d["industry"],False)
        scores = {}
        # 预测检验要求起点可买入；持有期间缺价沿用最近估值。
        ret = (mark.loc[end].astype(float)/mark.loc[start]-1)
        observed = ret.loc[ids].where(tradable.loc[start,ids])
        for name,panel in d["factors"].items():
            raw = z(panel.loc[signal,ids])
            clean = factor.zscore(factor.neutralize(raw,size,d["industry"]))
            for mode,s in [("原始",raw),("中性化",clean)]:
                ic_rows.append([end,name,mode,s.corr(observed,method="spearman")])
            scores[name] = clean
            eligible = observed.dropna().index
            group_rows.append([end,name,*groups(clean[eligible], observed[eligible])])
        acf = scores["ACF"]
        for g, bucket in size.groupby(pd.qcut(size.rank(method="first"),3,labels=False)):
            subset = bucket.index.intersection(eligible)
            a,r = acf[subset],observed[subset]
            q = groups(a,r)
            layer_rows.append([end,g,len(subset),a.corr(r,method="spearman"),q[-1]-q[0]])
        if amount_factor is not None:
            actual = amount_factor.loc[signal,ids].dropna()
            alt = factor.cross_section(actual,size,d["industry"])
            comparable = acf.loc[alt.index]
            alt_ic = alt.corr(observed,method="spearman")
            base_ic = comparable.corr(observed,method="spearman")
            coverage = len(alt)/len(ids)
        else:
            alt_ic = base_ic = coverage = np.nan
        b = z(-np.log(size)) + z(1/pb.loc[signal,ids])
        k = int(np.ceil(len(ids)*.2))
        picked = {}
        row = {"期末":end,"调仓":start,"信号":signal,"沪深300":index[end]/index[start]-1,
               "金额字段IC":alt_ic,"同样本代理IC":base_ic,"金额字段覆盖":coverage}
        for model,s in [("基准",b),("研究",b+acf)]:
            picked[model] = s.nlargest(k).index
            target = pd.Series(0.,index=stocks)
            target.loc[picked[model]] = 1/k
            old = positions[model]
            assert ret[old.gt(0) | (target.gt(0)&tradable.loc[start])].notna().all()
            row[model+"冻结"] = int((old.gt(0)&~tradable.loc[start]).sum())
            row[model+"买入受限"] = int((target.gt(0)&~tradable.loc[start]).sum())
            positions[model],row[model],row[model+"成交比"],row[model+"费"] = execute(
                old,target,tradable.loc[start],ret.fillna(0.))
            if end == dates[-1]:
                stale = ~tradable.loc[:end].tail(20).any()
                row[model+"期末20日无交易权重"] = positions[model][stale].sum()
        row["持仓重合"] = len(picked["基准"].intersection(picked["研究"]))/k
        week_rows.append(row)
        sample_rows.append([end,tradable.loc[signal].sum(),d["universe"].loc[signal].sum(),len(ids),k])
    w = pd.DataFrame(week_rows).set_index("期末")
    ic = pd.DataFrame(ic_rows,columns=["期末","因子","处理","IC"]).pivot(index="期末",columns=["因子","处理"],values="IC")
    q = pd.DataFrame(group_rows,columns=["期末","因子","Q1","Q2","Q3","Q4","Q5"]).set_index(["期末","因子"])
    layers = pd.DataFrame(layer_rows,columns=["期末","层","股票数","IC","高低差"]).set_index("期末")
    sample = pd.DataFrame(sample_rows,columns=["期末","可交易","非ST且满足上市条件","共同池","目标持股"]).set_index("期末")
    for frame,name in [(w,"周度账本"),(ic,"周IC"),(q,"五组收益"),(layers,"市值分层"),(sample,"样本")]:
        save(frame,name)
    performance = pd.DataFrame({m:stats(w[m]) for m in ("沪深300","基准","研究")},index=["年化收益","年化波动","夏普","最大回撤"])
    save(performance,"绩效")
    from statsmodels.api import OLS
    diff = w["研究"]-w["基准"]
    fit = OLS(diff,np.ones(len(w))).fit(cov_type="HAC",cov_kwds={"maxlags":4})
    ci = fit.conf_int().iloc[0]
    save(pd.DataFrame([[diff.mean(),*ci,fit.pvalues.iloc[0]]],
                      columns=["周均超额","区间下限","区间上限","p值"]),"增量检验")
    # 重合样本期，将周期改为月。仍沿用相同信号时滞和共同池。
    calendar = price.index[(price.index.year>=2021)&(price.index.year<=2023)]
    ends = pd.Series(calendar,index=calendar).groupby(calendar.to_period("M")).last().tolist()
    monthly = []
    for start,end in zip(ends,ends[1:]):
        signal = price.index[price.index.get_loc(start)-1]
        mask = d["universe"].loc[signal] & mv.loc[signal].gt(0) & pb.loc[signal].gt(0)
        for panel in d["factors"].values():
            mask &= panel.loc[signal].notna()
        ids = stocks[mask & stocks.isin(d["industry"].index)]
        returns = (mark.loc[end,ids]/mark.loc[start,ids]-1).where(tradable.loc[start,ids])
        monthly.append({name:factor.cross_section(panel.loc[signal,ids],mv.loc[signal,ids],
                       d["industry"]).corr(returns,method="spearman") for name,panel in d["factors"].items()})
    save(pd.DataFrame(monthly,index=ends[1:]),"重合期月IC")
    figures(w,ic,q)


def figures(w,ic,q):
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,"font.size":11})
    colors = ["#436480","#c07d32","#187664"]
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(FIGDIR/(name+".png"),dpi=170,bbox_inches="tight",facecolor="white")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,3.7))
    for n,c in zip(["PCF","VCF","ACF"],colors):
        ax.plot(ic.index,ic[n,"中性化"].cumsum(),label=n,color=c)
    ax.axvline(pd.Timestamp("2023-12-31"),ls="--",color="gray",lw=1,label="原研报样本结束")
    ax.legend(ncol=4); ax.set_ylabel("累计周 RankIC")
    finish(fig,"图1_累计IC")
    fig,axes=plt.subplots(1,3,figsize=(9,3.4),sharey=True)
    for ax,n,c in zip(axes,["PCF","VCF","ACF"],colors):
        means=q.xs(n,level="因子").mean()*100
        ax.bar(means.index,means,color=c);ax.axhline(0,lw=.7,color="gray");ax.set_title(n)
        ax.set_xlabel(f"高低差 {means.iloc[-1]-means.iloc[0]:.2f} 个百分点")
    axes[0].set_ylabel("平均周收益（%）")
    finish(fig,"图2_五组收益")
    fig,ax=plt.subplots(figsize=(8.4,3.7))
    for m,c in zip(["沪深300","基准","研究"],colors):
        nav=pd.concat([pd.Series([1.],index=[w["调仓"].iloc[0]]),(1+w[m]).cumprod()])
        ax.plot(nav.index,nav,label=m,color=c)
    ax.set_ylabel("净值（起点 = 1）");ax.legend(ncol=3)
    finish(fig,"图3_三方净值")
    fig,axes=plt.subplots(2,1,figsize=(8.4,4.6),sharex=True)
    for ax,m in zip(axes,["沪深300","基准"]):
        diff=(w["研究"]-w[m])*100
        ax.bar(w.index,diff,width=4,color=np.where(diff>=0,colors[2],colors[1]))
        ax.axhline(0,color="gray",lw=.7);ax.set_ylabel("百分点")
        ax.set_title("研究组合相对"+m,loc="left",fontsize=10)
    finish(fig,"图4_双基准周超额")


if __name__ == "__main__":
    run()
