#!/usr/bin/env python3
"""Calculate ext16_2101 holding-period returns versus Wind All A (881001.WI)."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


PERIODS = [
    ("2026-08-04", "2026-08-05", "2026-08-19", True),
    ("2026-08-18", "2026-08-19", "2026-09-02", True),
    ("2026-09-01", "2026-09-02", "2026-09-16", True),
    ("2026-09-15", "2026-09-16", "2026-09-30", True),
    ("2026-09-29", "2026-09-30", "2026-10-21", True),
    ("2026-10-20", "2026-10-21", "2026-10-23", False),
]


def args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor-client", type=Path, required=True)
    ap.add_argument("--weights", type=Path,
                    default=root / "results/weights_full_20210104_20261020.csv")
    ap.add_argument("--index", default="881001.WI")
    ap.add_argument("--cost", type=float, default=0.003,
                    help="Round-trip cost multiplied by one-way turnover")
    ap.add_argument("--out-csv", type=Path,
                    default=root / "results/excess_vs_winda_202608_202610.csv")
    ap.add_argument("--out-json", type=Path,
                    default=root / "results/excess_vs_winda_202608_202610.json")
    return ap.parse_args()


def load_factor(path: Path):
    spec = importlib.util.spec_from_file_location("quant_factor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    a = args()
    weights = pd.read_csv(a.weights, encoding="utf-8-sig")
    weights["日期"] = weights["日期"].astype(str)
    by_date = {d: set(g["代码"].astype(str)) for d, g in weights.groupby("日期")}
    signal_dates = [p[0] for p in PERIODS]
    previous = "2026-07-21"
    codes = sorted(set().union(*(by_date[d] for d in signal_dates)))
    dates = sorted(set(x for p in PERIODS for x in (p[1], p[2])))

    factor = load_factor(a.factor_client)
    conn = factor.get_connection("market")
    try:
        ph_dates = ",".join(["%s"] * len(dates))
        ph_codes = ",".join(["%s"] * (len(codes) + 1))
        sql = ("SELECT date, stock_id, vwap, adj_factor, close FROM stock_market "
               f"WHERE date IN ({ph_dates}) AND stock_id IN ({ph_codes})")
        with conn.cursor() as cur:
            cur.execute(sql, dates + codes + [a.index])
            cols = [x[0] for x in cur.description]
            price = pd.DataFrame.from_records(cur.fetchall(), columns=cols)
    finally:
        conn.close()

    price["date"] = price["date"].astype(str)
    price["stock_id"] = price["stock_id"].astype(str)
    stock = price[price["stock_id"] != a.index].copy()
    stock["adj_vwap"] = (pd.to_numeric(stock["vwap"], errors="coerce") *
                         pd.to_numeric(stock["adj_factor"], errors="coerce"))
    lookup = stock.set_index(["date", "stock_id"])["adj_vwap"]
    index_close = (price[price["stock_id"] == a.index]
                   .set_index("date")["close"].astype(float))

    rows = []
    prev_set = by_date[previous]
    for signal, buy, end, complete in PERIODS:
        held = by_date[signal]
        ids = sorted(held)
        p0 = np.array([lookup.get((buy, s), np.nan) for s in ids], dtype=float)
        p1 = np.array([lookup.get((end, s), np.nan) for s in ids], dtype=float)
        ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
        gross = float(np.mean(p1[ok] / p0[ok] - 1.0))
        turnover = 1.0 - len(held & prev_set) / 100.0
        net = gross - a.cost * turnover
        bench = float(index_close.loc[end] / index_close.loc[buy] - 1.0)
        rows.append({
            "signal_date": signal, "buy_date": buy, "end_date": end,
            "complete": complete, "priced": int(ok.sum()),
            "turnover": turnover, "gross_return": gross, "net_return": net,
            "winda_return": bench, "gross_excess": gross - bench,
            "net_excess": net - bench,
        })
        prev_set = held

    a.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with a.out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def compound(items, field):
        return float(np.prod([1.0 + r[field] for r in items]) - 1.0)

    groups = {}
    for month in ("2026-08", "2026-09", "2026-10"):
        subset = [r for r in rows if r["signal_date"].startswith(month)]
        groups[month] = {
            "n_periods": len(subset),
            "complete": all(r["complete"] for r in subset),
            "gross_return": compound(subset, "gross_return"),
            "net_return": compound(subset, "net_return"),
            "winda_return": compound(subset, "winda_return"),
        }
        groups[month]["gross_excess"] = (groups[month]["gross_return"] -
                                           groups[month]["winda_return"])
        groups[month]["net_excess"] = (groups[month]["net_return"] -
                                         groups[month]["winda_return"])

    summary = {
        "benchmark": a.index,
        "strategy_price": "adjusted VWAP",
        "benchmark_price": "close",
        "cost": a.cost,
        "periods": rows,
        "by_signal_month": groups,
        "all_including_partial": {
            "gross_return": compound(rows, "gross_return"),
            "net_return": compound(rows, "net_return"),
            "winda_return": compound(rows, "winda_return"),
        },
    }
    total = summary["all_including_partial"]
    total["gross_excess"] = total["gross_return"] - total["winda_return"]
    total["net_excess"] = total["net_return"] - total["winda_return"]
    a.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
