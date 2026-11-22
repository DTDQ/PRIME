#!/usr/bin/env python3
"""Reproduce saved proxy-index portfolios and audit calendar-year returns.

No training, source replacement, live scheduling, or portfolio publication.
Replay keeps saved target selections, supersedes old positions at the next
rebalance, executes at adjusted VWAP and marks calendar-year ends at close.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/zz1000_annual_audit_20261122"
SCHEMES = ["base", "ex10", "ex20", "topk"]
COST = .003  # Existing convention: 15bp per side times one-way turnover.
INDEX_CONFIG = {
    "hs300": dict(name="沪深300", code="000300.SH", topk=50, band="1–300",
                  official={2022: -.2163, 2023: -.1138, 2024: .1468, 2025: .1766}),
    "zz500": dict(name="中证500", code="000905.SH", topk=80, band="301–800",
                  official={2022: -.2031, 2023: -.0742, 2024: .0546, 2025: .3039}),
    "zz1000": dict(name="中证1000", code="000852.SH", topk=100, band="801–1800",
                   official={2022: -.2158, 2023: -.0628, 2024: .0120, 2025: .2749}),
}


def compound(x):
    return float(np.prod(1 + np.asarray(x)) - 1)


def annual_saved(block, source):
    result = []
    dates = np.array(block["dates"])
    bench = np.array(block["bench"])
    for scheme, values in block["ret"].items():
        gross = np.array(values)
        net = gross - COST * np.array(block["turnover"][scheme])
        for year in sorted(set(d[:4] for d in dates)):
            mask = np.char.startswith(dates, year)
            g, n, b = compound(gross[mask]), compound(net[mask]), compound(bench[mask])
            result.append(dict(source=source, scheme=scheme, year=year, n_periods=int(mask.sum()),
                               gross=g, net=n, benchmark=b, excess_pp=n-b,
                               relative_excess=(1+n)/(1+b)-1))
    return result


def rebuild_targets(block, periods, index="zz1000"):
    config = INDEX_CONFIG[index]
    z = np.load(ROOT / "data/prime_panel_ext16.npz", allow_pickle=True)
    days, ids = z["days"].astype(str), z["stock_ids"].astype(str)
    valid, forward = z["valid"], z["fwd_ret"]
    scores_z = np.load(ROOT / "results/ext16_2101/walkforward_scores_top100.npz", allow_pickle=True)
    universe = np.load(ROOT / "data/universe16" / f"{index}.npz", allow_pickle=True)
    assert np.array_equal(days, scores_z["days"].astype(str))
    assert np.array_equal(days, universe["days"].astype(str))
    assert np.array_equal(ids, universe["stock_ids"].astype(str))
    scores, mask = scores_z["scores"], universe["mask"]
    daymap = {d:i for i,d in enumerate(days)}
    weights = {s: {} for s in SCHEMES}
    prior = {s: None for s in SCHEMES}
    validation, holdings = [], []
    index_check = []
    periods = periods.set_index("decide_date")
    for number, day in enumerate(block["dates"]):
        t = daymap[day]
        row = periods.loc[day]
        equity = pd.read_parquet(ROOT / "data/stock_equity" / f"{day}.parquet").set_index("stock_id")
        gi = np.flatnonzero(valid[t] & mask[t] & np.isfinite(scores[t]) & np.isfinite(forward[t]))
        gi = np.array([i for i in gi if ids[i] in equity.index])
        cap = equity.loc[ids[gi], "float_a_share_cap"].to_numpy(float, copy=True)
        assert np.isfinite(cap).all() and (cap > 0).all()
        cap /= cap.sum()
        order = np.argsort(-scores[t, gi])
        selection = {"base": np.arange(len(gi)), "ex10": order[:int(len(gi)*.9)],
                     "ex20": order[:int(len(gi)*.8)], "topk": order[:config["topk"]]}
        prices = {}
        for endpoint in [row.buy_date, row.sell_date]:
            p = pd.read_parquet(ROOT / "data/stock_market" / f"{endpoint}.parquet").set_index("stock_id")
            prices[endpoint] = (p.vwap * p.adj_factor).reindex(ids).to_numpy(float)
            index_check.append(dict(date=endpoint, close=float(p.loc[config["code"], "close"])))
        for scheme, selection_index in selection.items():
            selected = gi[selection_index]
            w = cap[selection_index].copy()
            w = np.full(len(selected), 1/len(selected)) if scheme == "topk" else w/w.sum()
            dense = np.zeros(len(ids)); dense[selected] = w
            weights[scheme][row.buy_date] = dense
            fwd = forward[t, selected].astype(float)
            raw = prices[row.sell_date][selected]/prices[row.buy_date][selected]-1
            assert np.isfinite(raw).all()
            turnover = 1.0 if prior[scheme] is None else .5*np.abs(dense-prior[scheme]).sum()
            drift = np.zeros(len(ids)); drift[selected] = w*(1+fwd)
            prior[scheme] = drift/drift.sum()
            validation.append(dict(date=day, scheme=scheme, n_holdings=len(w),
                                   return_difference=float(w@fwd-block["ret"][scheme][number]),
                                   turnover_difference=float(turnover-block["turnover"][scheme][number]),
                                   raw_price_return_difference=float(w@raw-w@fwd)))
            if scheme == "ex20":
                holdings.extend(dict(signal_date=day, buy_date=row.buy_date, code=ids[i], weight=float(v))
                                for i,v in zip(selected,w))
    val = pd.DataFrame(validation)
    assert val.return_difference.abs().max() < 1e-10
    assert val.turnover_difference.abs().max() < 1e-10
    assert val.raw_price_return_difference.abs().max() < 1e-6
    ic = pd.DataFrame(index_check).drop_duplicates("date").set_index("date").close
    bp = periods.loc[block["dates"]]
    observed = ic.reindex(bp.sell_date).to_numpy()/ic.reindex(bp.buy_date).to_numpy()-1
    assert np.max(np.abs(observed-np.array(block["bench"]))) < 1e-12
    val.to_csv(OUT / "saved_result_reproduction.csv", index=False)
    pd.DataFrame(holdings).to_csv(OUT / "ex20_reconstructed_targets.csv", index=False)
    print("Saved return/turnover reproduction passed; max differences:", val.iloc[:,3:].abs().max().to_dict(), flush=True)
    return ids, weights, val


def replay(ids, targets, start, end, index="zz1000"):
    config = INDEX_CONFIG[index]
    calendar = pd.read_parquet(ROOT / "data/trade_cal.parquet")
    days = calendar.loc[calendar.is_trading_day.eq(1), "date"].astype(str)
    days = sorted(days[days.between(start, end)])
    shares = {s: np.zeros(len(ids)) for s in SCHEMES}
    cost_factor = {s: 1.0 for s in SCHEMES}
    started = {s: False for s in SCHEMES}
    last_close = np.full(len(ids), np.nan)
    records, events, anomalies = [], [], []
    first_benchmark = None
    for number, day in enumerate(days):
        frame = pd.read_parquet(ROOT / "data/stock_market" / f"{day}.parquet",
                                columns=["stock_id", "close", "vwap", "adj_factor"]).set_index("stock_id")
        index_close = float(frame.loc[config["code"], "close"])
        if first_benchmark is None:
            first_benchmark = index_close
        px = frame.reindex(ids)
        close = (px.close*px.adj_factor).to_numpy(float)
        vwap = (px.vwap*px.adj_factor).to_numpy(float)
        valid_close = np.isfinite(close)&(close>0)
        current_close = np.where(valid_close,close,last_close)
        valid_vwap = np.isfinite(vwap)&(vwap>0)
        execution = np.where(valid_vwap,vwap,current_close)
        daily = dict(date=day, benchmark_nav=index_close/first_benchmark, benchmark_close=index_close)
        for scheme in SCHEMES:
            old = shares[scheme]
            if day in targets[scheme]:
                new = targets[scheme][day]
                used = (old>0)|(new>0)
                if not (np.isfinite(execution[used])&(execution[used]>0)).all():
                    raise ValueError(f"unpriceable rebalance {day} {scheme}")
                fallback = used & ~valid_vwap
                if fallback.any():
                    anomalies.extend(dict(date=day,scheme=scheme,code=ids[i],kind="rebalance_vwap_fallback_close") for i in np.flatnonzero(fallback))
                nav = float(old[old>0]@execution[old>0]) if started[scheme] else 1.0
                oldw = np.zeros(len(ids)); oldw[old>0] = old[old>0]*execution[old>0]/nav
                to = float(.5*np.abs(new-oldw).sum()) if started[scheme] else 1.0
                fee = COST*to
                cost_factor[scheme] *= 1-fee
                shares[scheme] = np.zeros(len(ids))
                shares[scheme][new>0] = new[new>0]*nav/execution[new>0]
                started[scheme] = True
                events.append(dict(date=day,scheme=scheme,turnover=to,fee_fraction=fee,gross_nav_at_execution=nav))
            held = shares[scheme]>0
            if held.any():
                if not np.isfinite(current_close[held]).all():
                    raise ValueError(f"unpriceable holding {day} {scheme}")
                stale = held&~valid_close
                if stale.any():
                    anomalies.extend(dict(date=day,scheme=scheme,code=ids[i],kind="valuation_forward_fill_close") for i in np.flatnonzero(stale))
                gross_nav = float(shares[scheme][held]@current_close[held])
            else:
                gross_nav = 1.0
            daily[f"{scheme}_gross_nav"] = gross_nav
            daily[f"{scheme}_net_nav"] = gross_nav*cost_factor[scheme]
        records.append(daily)
        last_close = current_close
        if number%250==0:
            print("Replayed",day,number+1,"/",len(days),flush=True)
    nav = pd.DataFrame(records)
    nav.to_csv(OUT / "continuous_daily_nav.csv",index=False)
    pd.DataFrame(events).to_csv(OUT / "rebalance_costs.csv",index=False)
    pd.DataFrame(anomalies,columns=["date","scheme","code","kind"]).to_csv(OUT / "price_fallbacks.csv",index=False)
    return nav, anomalies


def calendar_years(nav):
    rows = []
    nav = nav.set_index("date")
    for year in sorted(set(d[:4] for d in nav.index))[1:]:
        end = nav.loc[nav.index.str.startswith(year)].iloc[-1]
        prev = nav.loc[nav.index < year+"-01-01"].iloc[-1]
        b = float(end.benchmark_nav/prev.benchmark_nav-1)
        for scheme in SCHEMES:
            g = float(end[f"{scheme}_gross_nav"]/prev[f"{scheme}_gross_nav"]-1)
            n = float(end[f"{scheme}_net_nav"]/prev[f"{scheme}_net_nav"]-1)
            rows.append(dict(year=int(year),scheme=scheme,start=prev.name,end=end.name,
                             gross=g,net=n,benchmark=b,excess_gross_pp=g-b,excess_net_pp=n-b,
                             relative_excess_net=(1+n)/(1+b)-1))
    return pd.DataFrame(rows)


def chart(annual, original, index="zz1000"):
    name = INDEX_CONFIG[index]["name"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams["font.family"] = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
    plt.rcParams["axes.unicode_minus"] = False
    cur=annual[annual.scheme.eq("ex20")].reset_index(drop=True)
    old=original[original.source.eq("index_enhance.json")&original.scheme.eq("ex20")]
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    x=np.arange(len(cur)); labs=[str(y) if y!=2026 else "2026\n至8月5日" for y in cur.year]
    axs[0].bar(x-.2,cur.net*100,.4,label="连续账户净收益",color="#117f89")
    axs[0].bar(x+.2,cur.benchmark*100,.4,label=f"{name}价格指数",color="#a1acb8")
    axs[1].bar(x-.2,old.excess_pp.to_numpy()*100,.4,label="原信号年份分组",color="#a1acb8")
    axs[1].bar(x+.2,cur.excess_net_pp*100,.4,label="连续账户／自然年末",color="#117f89")
    for i,v in enumerate(cur.excess_net_pp*100):
        axs[1].annotate(f"{v:+.2f}",(i+.2,v),xytext=(0,4 if v>=0 else -12),textcoords="offset points",ha="center",fontsize=9)
    axs[0].set_title("逐年收益（%）")
    axs[1].set_title("净超额＝组合收益－基准收益（百分点）")
    for ax in axs:
        ax.set_xticks(x,labs); ax.axhline(0,color="#555",linewidth=.8)
        ax.spines[["right","top"]].set_visible(False); ax.legend(fontsize=9);ax.grid(axis="y",alpha=.15)
    fig.suptitle(f"{name}市值代理组合 · 剔除末20%年度口径核查\n保留既有选股，跨fold新信号替换旧仓；不代表已消除前视偏差的真实指数增强回测",fontsize=14)
    fig.savefig(OUT/"annual_comparison.png",dpi=160)
    fig.savefig(OUT/"annual_comparison.pdf")
    plt.close(fig)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", choices=list(INDEX_CONFIG), default="zz1000")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = INDEX_CONFIG[args.index]
    name = config["name"]
    OUT = args.out or ROOT / "outputs" / f"{args.index}_annual_audit_20261122"
    OUT.mkdir(parents=True,exist_ok=True)
    block=json.loads((ROOT/"results/index_enhance.json").read_text())[name]
    periods=pd.read_csv(ROOT/"results/ext16_2101/walkforward_top100.csv")
    original=[]
    for filename in ["index_enhance.json","index_enhance_buf.json","index_enhance_tilt.json",f"opt_{args.index}.json"]:
        obj=json.loads((ROOT/"results"/filename).read_text())
        original.extend(annual_saved(obj.get(name,obj),filename))
    original=pd.DataFrame(original);original.to_csv(OUT/"saved_signal_year_returns_all_variants.csv",index=False)
    overlaps=periods[["decide_date","buy_date","sell_date"]].copy()
    overlaps["next_buy_date"]=overlaps.buy_date.shift(-1)
    overlaps=overlaps[overlaps.sell_date>overlaps.next_buy_date]
    overlaps.to_csv(OUT/"cross_fold_overlapping_intervals.csv",index=False)
    ids,targets,validation=rebuild_targets(block,periods,args.index)
    nav,anomalies=replay(ids,targets,"2020-12-31",periods.sell_date.max(),args.index)
    annual=calendar_years(nav)
    annual.to_csv(OUT/"calendar_year_returns.csv",index=False)
    annual.rename(columns={"year":"年份","scheme":"方案","start":"起点收盘日","end":"终点收盘日", "gross":"组合毛收益","net":"组合净收益","benchmark":f"{name}收益","excess_gross_pp":"毛超额_收益差","excess_net_pp":"净超额_收益差","relative_excess_net":"净超额_净值比"}).to_csv(OUT/"逐年收益复核.csv",index=False,encoding="utf-8-sig")
    # Official CSI factsheet values are rounded to two percentage decimal places.
    official=config["official"]
    for year,value in official.items():
        observed=annual[annual.year.eq(year)].benchmark.iloc[0]
        assert abs(observed-value)<.000051,(year,observed,value)
    c25=annual[annual.year.eq(2025)&annual.scheme.eq("ex20")].iloc[0].to_dict()
    old25=original[original.year.eq("2025")&original.source.eq("index_enhance.json")&original.scheme.eq("ex20")].iloc[0].to_dict()
    summary=dict(index=args.index,name=name,index_code=config["code"],original_2025=old25,calendar_2025=c25,n_overlap_intervals=len(overlaps),
                 n_price_fallbacks=len(anomalies),
                 validation_max_abs=validation[["return_difference","turnover_difference","raw_price_return_difference"]].abs().max().to_dict(),
                 official_factsheet=f"https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/{config['code'].split('.')[0]}factsheet.pdf",
                 methodology=["保留原代理池与已保存模型分数，不重训；原139期各方案收益和换手完整复现。",
                              "单一账户连续持仓；遇到下一信号执行日便替换旧仓，消除跨fold持有期重叠。",
                              "按复权VWAP成交、每日复权收盘价估值；年度为上年最后交易日收盘至当年最后交易日收盘。",
                              "费用沿用0.3%×单边换手；首次建仓仍按0.3%，在调仓时扣除，随后参与复利。原代码为持有期收益末直接减费用，时点略不同。",
                              "2021年1月5日前持有现金；2026为截至8月5日的部分年度。",
                              "复权行情延续原回测；基准仍为价格指数，而非全收益指数。",
                              f"Barra size排名{config['band']}代理池，非真实{name}历史成分/权重。",
                              "仍继承valid/score筛选中的未来收益可用性及次日交易状态；此复算只修正资金时间线和年度口径，不宣称完整无前视实盘回测。"])
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    chart(annual,original,args.index)
    print(annual[annual.scheme.eq("ex20")].to_string(index=False),flush=True)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
