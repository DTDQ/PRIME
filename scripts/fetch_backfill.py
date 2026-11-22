#!/usr/bin/env python
"""把 barra_factors / stock_ttm / trading_descriptors 补齐到更早的日期。

    python scripts/fetch_backfill.py --from 2016-01-04 --to 2018-12-31

本地这三个源只有 2019-01-02 起的 parquet，导致扩展面板（103 特征）的训练集
起点被卡在 2019，第一折训练段只有 ~450 天。数据库里其实回溯到 2016-01-04
（约 2800 只/天），补下来就能给出 3 年训练 + 1 年验证的完整切分。

按天写 parquet，与已有文件同构（同目录、同文件名、同列），已存在的跳过。
表名映射：
    factors.barra_factors            -> data/barra_factors/
    factors.alpha_trading_descriptors-> data/trading_descriptors/
    market.stock_ttm                 -> data/stock_ttm/
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

SKILL = Path(__file__).resolve().parents[1] / '.claude/skills/quant-data'
PY = sys.executable

SRC = {
    "barra_factors": ("factors", "barra_factors"),
    "trading_descriptors": ("factors", "alpha_trading_descriptors"),
    "stock_ttm": ("market", "stock_ttm"),
}


def cols_of(outdir: Path) -> list[str]:
    """用已有的一个文件确定列集合，保证补下来的和现有的同构。

    注意：已有 parquet **不含 date 列**（日期在文件名里），所以查询时要
    额外 SELECT date 用于分组，写盘前再 drop 掉。
    """
    p = sorted(outdir.glob("*.parquet"))[0]
    return list(pd.read_parquet(p).columns)


def fetch_month(db: str, table: str, cols: list[str], lo: str, hi: str) -> pd.DataFrame:
    sel = ",".join(f"`{c}`" for c in (["date"] + [c for c in cols if c != "date"]))
    sql = (f"SELECT {sel} FROM {table} "
           f"WHERE date >= '{lo}' AND date <= '{hi}'")
    r = subprocess.run([PY, str(SKILL / "factor.py"), "sql", sql,
                        "--db", db, "--limit", "999999", "--csv"],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"{table} {lo}~{hi} 取数失败: {r.stderr[:300]}")
    from io import StringIO
    return pd.read_csv(StringIO(r.stdout))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="lo", default="2016-01-04")
    ap.add_argument("--to", dest="hi", default="2018-12-31")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--only", nargs="*", default=None, help="只补这几个源")
    args = ap.parse_args()

    edges = month_ranges(args.lo, args.hi)

    for name, (db, table) in SRC.items():
        if args.only and name not in args.only:
            continue
        outdir = args.data_dir / name
        cols = cols_of(outdir)
        have = {p.stem for p in outdir.glob("*.parquet")}
        print(f"\n=== {name} ({db}.{table})  {len(cols)} 列  已有 {len(have)} 天 ===",
              flush=True)
        for lo, hi in edges:
            df = fetch_month(db, table, cols, lo, hi)
            if df.empty:
                print(f"  {lo}~{hi}  无数据"); continue
            df["date"] = pd.to_datetime(df["date"]).dt.strftime('%Y-%m-%d')
            wrote = 0
            for d, sub in df.groupby("date"):
                if d in have:
                    continue
                if sub['stock_id'].duplicated().any():
                    raise RuntimeError(f'{table} {d}: duplicate stock_id')
                target = outdir / f'{d}.parquet'
                temp = target.with_suffix('.parquet.tmp')
                sub.drop(columns=["date"]).to_parquet(temp, index=False)
                os.replace(temp, target)
                have.add(d)
                wrote += 1
            print(f"  {lo}~{hi}  {len(df):>7} 行 -> 新写 {wrote} 天", flush=True)
    print("\n完成。重新运行 scripts/extend_panel.py 生成更长的面板。")


def month_ranges(start: str, end: str) -> list[tuple[str, str]]:
    """Include partial months, including intervals entirely inside one month."""
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    if lo > hi:
        raise ValueError('start date must not be after end date')
    return [(max(lo, p.start_time).date().isoformat(),
             min(hi, p.end_time).date().isoformat())
            for p in pd.period_range(lo.to_period('M'), hi.to_period('M'), freq='M')]


if __name__ == "__main__":
    main()
