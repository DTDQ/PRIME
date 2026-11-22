#!/usr/bin/env python
"""拉取宏观序列，存成 data/macro.parquet。

    python scripts/fetch_macro.py --from 2018-06-01 --to 2026-08-13

论文 4.1：`we also use external macroeconomic variables like treasury yields,
CPI growth, and the VIX to build a condition vector z`。关键是**外部**宏观 ——
不能从股票截面自己聚合出来，否则 Macro-Aware Modulation 就退化成又一个截面特征。

本机可达的源（2026-08-13 实测）：
  iFinD  T00.CFE / TF00.CFE   10Y / 5Y 国债期货 -> 中国利率
         000300.SH / 000905.SH 沪深300 / 中证500 -> 市场状态、大小盘风格
  FRED   DGS10 / DGS2 / CPIAUCSL / VIXCLS       -> 美债、美国CPI、VIX

**和论文的偏离**：中国 CPI 只能走 Wind EDB，而 WindPy 无 Linux 版，iFinD 的
edb_service 月度配额已耗尽（errorcode -4318）。所以 CPI 用美国 CPIAUCSL 同比
代替。对 A 股来说这不是等价物，但它和全球风险偏好相关，且论文的 VIX 本来
也是美国指标。这一条必须在结论里说明。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SKILL = Path(__file__).resolve().parents[1] / ".claude/skills/quant-data"
PY = sys.executable

IFIND_CODES = {
    "cn_bond10y": "T00.CFE",      # 10年期国债期货主力
    "cn_bond5y": "TF00.CFE",      # 5年期国债期货主力
    "csi300": "000300.SH",
    "csi500": "000905.SH",
}
FRED_SERIES = ["DGS10", "DGS2", "CPIAUCSL", "VIXCLS"]


def _run(cmd: list[str], timeout: int = 300) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[-4:])} 失败:\n{r.stderr[-800:]}")
    return r.stdout


def fetch_ifind(start: str, end: str) -> pd.DataFrame:
    """iFinD 一次最多给一段，长区间按年切以免超时/截断。"""
    codes = ",".join(IFIND_CODES.values())
    inv = {v: k for k, v in IFIND_CODES.items()}
    frames = []
    for y0 in range(int(start[:4]), int(end[:4]) + 1):
        s = max(start, f"{y0}-01-01")
        e = min(end, f"{y0}-12-31")
        if s > e:
            continue
        print(f"  iFinD {s}..{e}", flush=True)
        out = _run([PY, str(SKILL / "ifind.py"), "history", "--codes", codes,
                    "--indicators", "close", "--startdate", s, "--enddate", e,
                    "--compact"])
        js = json.loads(out)
        if js.get("errorcode"):
            raise RuntimeError(f"iFinD: {js.get('errmsg')}")
        for tb in js["tables"]:
            name = inv[tb["thscode"]]
            frames.append(pd.DataFrame({"date": tb["time"], name: tb["table"]["close"]})
                          .set_index("date"))
    df = pd.concat(frames).groupby(level=0).first().sort_index()
    df.index = pd.to_datetime(df.index)
    return df


def fetch_fred(start: str, end: str) -> pd.DataFrame:
    print(f"  FRED {','.join(FRED_SERIES)}", flush=True)
    out = _run([PY, str(SKILL / "fred.py"), "fetch", ",".join(FRED_SERIES),
                "--from", start, "--to", end, "--csv"])
    from io import StringIO
    df = pd.read_csv(StringIO(out))
    df.columns = [c.split(" ")[0] for c in df.columns]
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def build(start: str, end: str) -> pd.DataFrame:
    cn = fetch_ifind(start, end)
    us = fetch_fred(start, end)
    # 日历以 A 股交易日为准（iFinD 指数就是 A 股日历），美国序列前向填充
    df = cn.join(us, how="left").ffill()

    out = pd.DataFrame(index=df.index)
    # --- 中国利率：国债期货价格涨 = 收益率降，取负对数收益使其和"收益率变化"同向 ---
    out["cn_rate_10y_chg"] = -np.log(df["cn_bond10y"]).diff(20)
    out["cn_rate_5y_chg"] = -np.log(df["cn_bond5y"]).diff(20)
    out["cn_term_spread"] = np.log(df["cn_bond10y"]) - np.log(df["cn_bond5y"])
    # --- 中国市场状态 ---
    r300 = np.log(df["csi300"]).diff()
    out["csi300_ret_20d"] = r300.rolling(20).sum()
    out["csi300_vol_20d"] = r300.rolling(20).std() * np.sqrt(252)
    out["size_style"] = (np.log(df["csi500"]) - np.log(df["csi300"])).diff(20)
    # --- 美国 / 全球 ---
    out["us_dgs10"] = df["DGS10"]
    out["us_term_spread"] = df["DGS10"] - df["DGS2"]
    out["us_cpi_yoy"] = df["CPIAUCSL"].pct_change(252) * 100   # 月频序列已 ffill 成日频
    out["vix"] = df["VIXCLS"]

    return out.dropna(how="all")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2018-06-01",
                    help="要比面板起点早至少 1 年（宏观编码要回看 T 个月）")
    ap.add_argument("--to", dest="end", default="2026-08-13")
    ap.add_argument("--out", type=Path, default=Path("data/macro.parquet"))
    args = ap.parse_args()

    print(f"拉取宏观 {args.start}..{args.end}", flush=True)
    df = build(args.start, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)

    print(f"\n写出 {args.out}  {df.shape[0]} 天 x {df.shape[1]} 个指标")
    print(f"区间 {df.index[0].date()} .. {df.index[-1].date()}")
    print(df.describe().T[["count", "mean", "std", "min", "max"]].round(3).to_string())
    na = df.isna().mean()
    if (na > 0).any():
        print("\n缺失率:")
        print(na[na > 0].round(4).to_string())


if __name__ == "__main__":
    main()
