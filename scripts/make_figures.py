"""Baseline figures (val, base model, 0-shot vs 3-shot) -> outputs/figures/*.png.

    python scripts/make_figures.py

Reads outputs/base_val_{0,3}shot and data/splits/manifest.json.
CIs: 95% bootstrap, 10000 resamples, seed 0 (same as paired_compare.py).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures"
RUNS = {"0-shot": ROOT / "outputs/base_val_0shot", "3-shot": ROOT / "outputs/base_val_3shot"}

# colors: default categorical slots 1-2 (checked for color blindness), text in gray inks
C = {"0-shot": "#257de0", "3-shot": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_metrics(scores):
    metrics = [("full_correct", "Full-call accuracy\n(MAIN, Eq. 2, raw output)"),
               ("full_correct_lenient", "Full-call accuracy\n(after fixing JSON slips)"),
               ("json_valid", "Valid JSON"),
               ("schema_compliant", "Schema compliance"),
               ("tool_correct", "Tool accuracy"),
               ("arg_f1", "Argument F1\n(tool-correct rows)")]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    h = 0.36
    for j, (run, rows) in enumerate(scores.items()):
        for i, (k, _) in enumerate(metrics):
            vals = [r[k] for r in rows if r.get(k) is not None]  # arg_f1 is None when the tool is wrong
            m = np.mean(vals) * 100
            lo, hi = boot_ci(vals) * 100
            y = i + (j - 0.5) * (h + 0.04)
            ax.barh(y, m, height=h, color=C[run], label=run if i == 0 else None)
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
            ax.text(hi + 0.6, y, f"{m:.1f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(metrics)), [t for _, t in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("% of 300 val samples (bars: 95% bootstrap CI)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Base Qwen3-1.7B on val: 0-shot vs 3-shot", loc="left", fontsize=12, color=INK)
    ax.text(0, -0.14, "Full-call (main) +4.3 pt [1.0, 7.7], McNemar exact p = 0.015. After fixing JSON slips: "
            "+1.0 pt, p = 0.61.\nSo the 3 demos mainly fix the format. Gold answers themselves pass "
            "the schema check only 99.0%.",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="top")
    save(fig, "fig1_metrics_0shot_vs_3shot.png")


def fig_by_args(summaries):
    groups = ["0-1", "2", "3+"]
    n = [summaries["0-shot"]["by_n_args"][g]["n"] for g in groups]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    w = 0.36
    x = np.arange(len(groups))
    for j, run in enumerate(summaries):
        v = [summaries[run]["by_n_args"][g]["full_correct"] * 100 for g in groups]
        b = ax.bar(x + (j - 0.5) * (w + 0.03), v, width=w, color=C[run], label=run)
        ax.bar_label(b, fmt="%.1f", padding=2, fontsize=9, color=INK)
    ax.set_xticks(x, [f"{g} args\n(n = {k})" for g, k in zip(groups, n)])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Full-call accuracy (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("More arguments, more mistakes (val)", loc="left", fontsize=12, color=INK)
    save(fig, "fig2_accuracy_by_n_args.png")


def fig_error_gap(errors0, audit):
    # every 0-shot miss (main metric) goes to exactly one bucket
    label_of = {i: k for k, ids in audit.items() if k in "MSGK" for i in ids}  # manual audit: id -> M/S/G/K
    n = {"F": 0, "type_only": 0, "extra_arg_default": 0, "M": 0, "S": 0, "G": 0, "K": 0}
    for e in errors0:
        if e["category"] == "invalid_format":
            n["F"] += 1
        elif e["detail"] in ("type_only", "extra_arg_default"):
            n[e["detail"]] += 1
        else:
            n[label_of[str(e["id"])]] += 1
    parts = [  # (label, count, color, note)
        ("Correct", 300 - len(errors0), "#d9d9d9", ""),
        ("Broken JSON", n["F"], "#f2a600", "invalid raw output; counted wrong by Eq. 2"),
        ("Writing style only", n["type_only"] + n["extra_arg_default"] + n["S"], "#257de0",
         f"{n['type_only']} int/float, {n['extra_arg_default']} filled a default, {n['S']} case/format"),
        ("Model really wrong", n["M"], "#f47230", "wrong value, missing / made-up arg, wrong tool"),
        ("Gold answer noisy", n["G"], "#00b894", "gold contradicts query or fills unasked defaults"),
        ("Needs outside info", n["K"], "#6a4ce2", "an ID / fact not in the query"),
    ]
    assert sum(p[1] for p in parts) == 300, "categories don't add up to 300"
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    left = 0
    for label, k, col, _ in parts:
        ax.barh(0, k, left=left, color=col, height=0.5, edgecolor="white", linewidth=2)
        if k >= 15:
            ax.text(left + k / 2, 0, f"{k}", ha="center", va="center", fontsize=9,
                    color=INK if col == "#d9d9d9" else "white", fontweight="bold")
        left += k
    ax.set_xlim(0, 300)
    ax.set_ylim(-0.4, 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("val samples (300), zero-shot base model")
    ax.set_title(f"Where the 0-shot misses come from ({len(errors0)} of 300 wrong)",
                 loc="left", fontsize=12, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in parts]
    labels = [f"{l}: {k}" + (f"  ({n})" if n else "") for l, k, _, n in parts]
    ax.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.35),
              fontsize=8.5, ncol=1)
    save(fig, "fig3_zero_shot_error_sources.png")


def fig_data_funnel(manifest):
    fs = manifest["filter_stats"]
    sz = manifest["sizes"]
    steps = [("Raw xLAM-60k", fs["raw"]),
             ("Single-call & valid", fs["after_validity_filters"]),
             ("After dedup\n(clean pool)", fs["clean_pool"]),
             ("Sampled\n(train+val+test)", sum(sz.values()))]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(steps))
    b = ax.barh(y, [v for _, v in steps], color="#257de0", height=0.55)
    ax.bar_label(b, labels=[f"{v:,}" for _, v in steps], padding=3, fontsize=9, color=INK)
    ax.set_yticks(y, [s for s, _ in steps])
    ax.invert_yaxis()
    ax.set_xlim(0, 68000)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Data pipeline (seed 42)", loc="left", fontsize=12, color=INK)
    ax.text(0, -0.2, f"Split: train {sz['train']:,} / val {sz['val']} / test {sz['test']}, no query shared "
            f"between splits. Dropped: {fs['drop_not_single_call']:,} multi/zero-call, "
            f"{fs['drop_duplicate_query']:,} duplicates, {fs['drop_conflicting_duplicate_query']} conflicting.",
            transform=ax.transAxes, fontsize=8, color=INK2, va="top", wrap=True)
    save(fig, "fig0_data_pipeline.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = {k: read_jsonl(p / "scores.jsonl") for k, p in RUNS.items()}
    summaries = {k: json.loads((p / "summary.json").read_text(encoding="utf-8")) for k, p in RUNS.items()}
    for k, rows in scores.items():  # make sure figures match summary.json
        assert len(rows) == 300 and abs(np.mean([r["full_correct"] for r in rows]) - summaries[k]["full_correct"]) < 1e-9
    manifest = json.loads((ROOT / "data/splits/manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((RUNS["0-shot"] / "manual_audit.json").read_text(encoding="utf-8"))
    fig_data_funnel(manifest)
    fig_metrics(scores)
    fig_by_args(summaries)
    fig_error_gap(read_jsonl(RUNS["0-shot"] / "errors.jsonl"), audit)


if __name__ == "__main__":
    sys.exit(main())
