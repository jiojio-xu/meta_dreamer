#!/usr/bin/env python3
"""Select representative exiD merge tracks by lightweight dedup + stratified sampling."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd


DATASET_DIR = os.environ.get(
    "EXID_DATASET_DIR",
    "/Users/jiojio/Downloads/exiD-dataset-v2.1.zip/exiD-dataset-v2.1",
)
DATA_DIR = os.path.join(DATASET_DIR, "data")


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def build_features(cache: dict, exclude_locs: set[int]) -> list[dict]:
    """Build per-track features for sampling."""
    by_rec: dict[int, list[dict]] = defaultdict(list)
    for loc, entries in cache.items():
        if int(loc) in exclude_locs:
            continue
        for e in entries:
            by_rec[int(e["rid"])].append(
                {
                    "loc": int(loc),
                    "rid": int(e["rid"]),
                    "tid": int(e["tid"]),
                    "merge_idx": int(e.get("merge_idx", 0)),
                }
            )

    rows: list[dict] = []
    for rid, items in sorted(by_rec.items()):
        csv_path = os.path.join(DATA_DIR, f"{rid:02d}_tracks.csv")
        if not os.path.exists(csv_path):
            continue
        tids = {x["tid"] for x in items}
        df = pd.read_csv(
            csv_path,
            usecols=["trackId", "frame", "lonVelocity", "lonAcceleration", "laneletId"],
            low_memory=False,
        )
        df = df[df["trackId"].isin(tids)]
        if len(df) == 0:
            continue

        grouped = {int(tid): g.sort_values("frame") for tid, g in df.groupby("trackId")}
        for item in items:
            g = grouped.get(item["tid"])
            if g is None or len(g) < 5:
                continue
            n = len(g)
            mean_v = float(g["lonVelocity"].mean())
            std_v = float(g["lonVelocity"].std(ddof=0))
            max_abs_acc = float(g["lonAcceleration"].abs().max())
            lanelet_n = int(g["laneletId"].nunique())
            merge_norm = _safe_div(float(item["merge_idx"]), max(n - 1, 1))
            rows.append(
                {
                    **item,
                    "n_frames": n,
                    "mean_v": mean_v,
                    "std_v": std_v,
                    "max_abs_acc": max_abs_acc,
                    "lanelet_n": lanelet_n,
                    "merge_norm": merge_norm,
                }
            )
    return rows


def bucket_key(r: dict) -> tuple:
    """Discrete bucket for dedup and diversity preserving sampling."""
    return (
        int(r["loc"]),
        int(r["n_frames"] // 100),
        int(r["mean_v"] // 3),
        int(r["std_v"] // 1.5),
        int(r["max_abs_acc"] // 0.8),
        int(r["lanelet_n"]),
        int(r["merge_norm"] * 8),
    )


def select_tracks(rows: list[dict], target_total: int, per_bucket_cap: int) -> list[dict]:
    by_loc: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_loc[r["loc"]].append(r)

    total_rows = len(rows)
    selected: list[dict] = []

    for loc, loc_rows in sorted(by_loc.items()):
        loc_target = max(1, round(target_total * len(loc_rows) / max(total_rows, 1)))
        buckets: dict[tuple, list[dict]] = defaultdict(list)
        for r in loc_rows:
            buckets[bucket_key(r)].append(r)

        picked = []
        # keep short/long edge cases and center exemplar in each bucket
        for _, cand in buckets.items():
            cand = sorted(cand, key=lambda x: x["n_frames"])
            if not cand:
                continue
            if len(cand) <= per_bucket_cap:
                picked.extend(cand)
                continue
            keep = [cand[0], cand[len(cand) // 2], cand[-1]]
            # deterministic spread
            step = max(1, len(cand) // per_bucket_cap)
            keep.extend(cand[::step][:per_bucket_cap])
            uniq = {(x["rid"], x["tid"]): x for x in keep}
            picked.extend(uniq.values())

        # loc-level cap
        picked = sorted(picked, key=lambda x: (x["rid"], x["tid"]))
        if len(picked) > loc_target:
            stride = len(picked) / loc_target
            picked = [picked[min(int(i * stride), len(picked) - 1)] for i in range(loc_target)]
        selected.extend(picked)

    # global cap
    if len(selected) > target_total:
        selected = sorted(selected, key=lambda x: (x["loc"], x["rid"], x["tid"]))
        stride = len(selected) / target_total
        selected = [selected[min(int(i * stride), len(selected) - 1)] for i in range(target_total)]

    return selected


def save_distribution_plot(rows: list[dict], selected: list[dict], out_png: str) -> None:
    """Plot original-vs-selected distribution comparison."""
    if not rows or not selected:
        return
    df_all = pd.DataFrame(rows)
    df_sel = pd.DataFrame(selected)

    metrics = [
        ("n_frames", "trajectory length (frames)"),
        ("mean_v", "mean longitudinal speed (m/s)"),
        ("std_v", "longitudinal speed std (m/s)"),
        ("max_abs_acc", "max |longitudinal accel| (m/s^2)"),
        ("lanelet_n", "lanelet count"),
        ("merge_norm", "normalized merge index"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, (key, title) in enumerate(metrics):
        ax = axes[i]
        bins = 30
        ax.hist(df_all[key], bins=bins, alpha=0.45, label="original(train)", density=True)
        ax.hist(df_sel[key], bins=bins, alpha=0.45, label="selected", density=True)
        ax.set_title(title)
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle("Representative Track Selection: Distribution Comparison", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="mirro_data_map/exid_merge_cache.json")
    parser.add_argument("--out", default="mirro_data_map/exid_merge_cache_selected.json")
    parser.add_argument("--target-total", type=int, default=2000)
    parser.add_argument("--per-bucket-cap", type=int, default=6)
    parser.add_argument("--exclude-locs", default="1,3", help="Comma-separated loc IDs to exclude (e.g. validation set)")
    parser.add_argument("--plot-out", default="mirro_data_map/exid_selection_distribution.png")
    args = parser.parse_args()

    with open(args.cache, "r") as f:
        cache = json.load(f)

    exclude_locs = {int(x) for x in args.exclude_locs.split(",") if x.strip()}

    rows = build_features(cache, exclude_locs=exclude_locs)
    selected = select_tracks(rows, args.target_total, args.per_bucket_cap)
    save_distribution_plot(rows, selected, args.plot_out)

    out = defaultdict(list)
    for r in selected:
        out[str(r["loc"])].append(
            {
                "rid": int(r["rid"]),
                "tid": int(r["tid"]),
                "merge_idx": int(r["merge_idx"]),
                "loc_id": int(r["loc"]),
            }
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    total_orig = sum(len(v) for k, v in cache.items() if int(k) not in exclude_locs)
    total_sel = sum(len(v) for v in out.values())
    print(f"original(train_only)={total_orig}, selected={total_sel}, ratio={total_sel/max(total_orig,1):.3f}")
    print(f"excluded_locs={sorted(exclude_locs)}")
    for loc in sorted(out.keys(), key=int):
        print(f"loc {loc}: {len(cache.get(loc, []))} -> {len(out[loc])}")
    print(f"plot={args.plot_out}")


if __name__ == "__main__":
    main()
