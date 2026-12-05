"""Final figures for the report and poster -> outputs/figures/<split>/*.png and *.pdf.

    python scripts/make_figures.py                 # test split (the reported results)
    python scripts/make_figures.py --split val
    python scripts/make_figures.py --only fig1 fig4

  fig1_main_results     2x2 grouped bars (prompting x model), full-call accuracy, 95% CI, paired tests
  fig2_error_types      error types of the wrong samples in A/B/C/D (stacked counts)
  fig3_by_n_calls       full-call accuracy by number of gold calls (1 / 2 / 3+) x 4 configs
  fig4_training_curve   LoRA training loss per step + validation loss at the end of each epoch
  fig5_by_n_tools       full-call accuracy by number of candidate tools (1 / 2-3 / 4+) x 4 configs

Numbers come from outputs/runs/*/scores.jsonl through the same code as scripts/compare_all.py
(fc/report.py, fc/stats.py): 95% bootstrap CI, 10,000 resamples, seed 0; exact McNemar; Holm over the
four planned comparisons. No GPU needed.

Colour: hue = model (blue base, orange LoRA), hatching = 3-shot, and every bar also carries its
A/B/C/D letter, so nothing depends on colour alone (palette checked for colour-blind separation).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.errors import CATEGORIES  # noqa: E402
from fc.io import read_jsonl  # noqa: E402
from fc.metrics import GROUP_ORDER, groups_of  # noqa: E402
from fc.paths import CHECKPOINT_DIR, FIGURE_DIR  # noqa: E402
from fc.report import COMPARISONS, CONFIGS, LABEL, MODEL, SHOTS, load_runs, vec  # noqa: E402
from fc.stats import bootstrap_ci, holm, mcnemar_exact, paired_bootstrap  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HUE = {"base": "#257de0", "lora": "#f47230"}
ERR_COLOR = dict(zip(CATEGORIES, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")))
ERR_NAME = {"invalid_format": "Invalid format", "wrong_call_count": "Wrong call count",
            "wrong_tool": "Wrong tool", "missing_argument": "Missing argument",
            "extra_argument": "Extra argument", "wrong_value": "Wrong argument value"}
# Headline claims were written for (and checked against) the test results. Any other split gets a
# neutral title, because a claim that holds on test need not hold there (e.g. val, 1 candidate tool).
CLAIM = {"fig1": "LoRA adds about 10 points; three demos add no measurable gain",
         "fig2": "LoRA removes format and extra-argument errors, but omits arguments more often",
         "fig3": "LoRA helps at every call count, including multi-call requests",
         "fig5": "LoRA helps whether there are few or many candidate tools"}
NEUTRAL = {"fig1": "Full-call accuracy of the four configurations", "fig2": "Error types of the four configurations",
           "fig3": "Full-call accuracy by number of gold calls", "fig5": "Full-call accuracy by number of candidate tools"}


def headline(fig_id, split):
    return (CLAIM if split == "test" else NEUTRAL)[fig_id] + ("" if split == "test" else f" ({split})")


DARK_TEXT_ON = {"#f2a600"}  # fills that take near-black labels; the rest take white

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "Inter", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "ytick.left": False, "xtick.bottom": False, "figure.dpi": 150,
    "hatch.linewidth": 1.2, "hatch.color": "white", "pdf.fonttype": 42,
})


def bar_style(cfg: str) -> dict:
    """Hue = model, white 45-degree hatch = 3-shot. White edge = the gap between neighbouring bars."""
    return {"color": HUE[MODEL[cfg]], "hatch": "///" if SHOTS[cfg] else None, "edgecolor": "white", "linewidth": 1.5}


def config_legend(ax, **kw):
    handles = [Patch(facecolor=HUE[MODEL[k]], hatch="///" if SHOTS[k] else None, edgecolor="white",
                     label=f"{k}  {LABEL[k]}") for k in CONFIGS]
    ax.legend(handles=handles, frameon=False, handlelength=1.6, handleheight=1.1, **kw)


def titles(fig, ax, title, subtitle):
    """Bold claim on top, grey one-line description under it (both left-aligned above the plot)."""
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 10), textcoords="offset points",
                fontsize=9.5, color=INK2, va="bottom", ha="left")
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 28), textcoords="offset points",
                fontsize=12.5, color=INK, fontweight="bold", va="bottom", ha="left")


def pct_axis(ax, top=100):
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Full-call accuracy (%)")


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)
    print("wrote", out / f"{name}.png", "(+ .pdf)")


def acc(runs, cfg, ids=None):
    v = vec(runs, cfg, "full_correct", ids)
    lo, hi = bootstrap_ci(v)
    return 100 * sum(v) / len(v), 100 * lo, 100 * hi


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


# ---- fig 1: main result ----------------------------------------------------------------------
def fig_main(runs, out):
    n = len(runs["ids"])
    tests = {}
    for a, b, _ in COMPARISONS:
        va, vb = vec(runs, a), vec(runs, b)
        tests[(a, b)] = {**paired_bootstrap(va, vb), **mcnemar_exact(va, vb)}
    for key, p in zip(tests, holm([t["p"] for t in tests.values()])):
        tests[key]["p_holm"] = p

    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    w, gap = 0.3, 0.03
    pos = {"A": 0 - (w + gap) / 2, "C": 0 + (w + gap) / 2, "B": 1 - (w + gap) / 2, "D": 1 + (w + gap) / 2}
    tops = {}
    for k in CONFIGS:
        m, lo, hi = acc(runs, k)
        ax.bar(pos[k], m, width=w, color=HUE[MODEL[k]], edgecolor="white", linewidth=1.5)
        ax.errorbar(pos[k], m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3.5)
        ax.text(pos[k], hi + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
        ax.text(pos[k], 2.5, k, ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
        tops[k] = hi
    for a, b in (("A", "C"), ("B", "D")):  # LoRA effect inside each prompting condition
        t = tests[(a, b)]
        y = max(tops[a], tops[b]) + 8.5
        ax.plot([pos[a], pos[a], pos[b], pos[b]], [y - 1.2, y, y, y - 1.2], color=INK2, lw=1)
        ax.text((pos[a] + pos[b]) / 2, y + 0.8,
                f"{100 * t['diff']:+.1f} pt  [{100 * t['ci'][0]:+.1f}, {100 * t['ci'][1]:+.1f}]\n{fmt_p(t['p_holm'])}",
                ha="center", va="bottom", fontsize=9, color=INK, linespacing=1.3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_xticks([0, 1], ["0-shot", "3-shot (3 fixed demos)"], fontsize=10.5, color=INK)
    ax.set_xlim(-0.6, 1.6)
    pct_axis(ax, top=110)
    ax.legend(handles=[Patch(facecolor=HUE["base"], label="Qwen3-1.7B (base)"),
                       Patch(facecolor=HUE["lora"], label="Qwen3-1.7B + LoRA")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, handlelength=1.3)
    ab, cd = tests[("A", "B")], tests[("C", "D")]
    titles(fig, ax, headline("fig1", runs["split"]),
           f"Full-call accuracy on the {runs['split']} set (n = {n:,}). Error bars: 95% bootstrap CI.")
    fig.text(0.02, -0.04,
             f"Brackets: paired difference [95% bootstrap CI], exact McNemar p after Holm correction (4 comparisons).\n"
             f"Demo effect: base A to B {100 * ab['diff']:+.1f} pt [{100 * ab['ci'][0]:+.1f}, {100 * ab['ci'][1]:+.1f}], "
             f"{fmt_p(ab['p_holm'])};  LoRA C to D {100 * cd['diff']:+.1f} pt [{100 * cd['ci'][0]:+.1f}, "
             f"{100 * cd['ci'][1]:+.1f}], {fmt_p(cd['p_holm'])}.",
             fontsize=8.3, color=INK2, va="top", linespacing=1.4)
    save(fig, out, "fig1_main_results")


# ---- fig 2: error types ------------------------------------------------------------------------
def fig_errors(runs, out):
    n = len(runs["ids"])
    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    y = np.arange(len(CONFIGS))
    for i, k in enumerate(CONFIGS):
        left = 0
        for c in CATEGORIES:
            v = runs["errors"][k]["category"][c]
            ax.barh(i, v, left=left, height=0.56, color=ERR_COLOR[c], edgecolor="white", linewidth=1.6)
            if v >= 13:  # label only where the number fits inside the segment
                ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=9, fontweight="bold",
                        color=INK if ERR_COLOR[c] in DARK_TEXT_ON else "white")
            left += v
        ax.text(left + 4, i, f"{left} wrong", ha="left", va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(y, [f"{k}  {LABEL[k]}" for k in CONFIGS], fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(runs["errors"][k]["n_errors"] for k in CONFIGS) * 1.17)
    ax.set_xlabel(f"Wrong samples out of {n:,} (each counted once, first matching type)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.legend(handles=[Patch(facecolor=ERR_COLOR[c], label=ERR_NAME[c]) for c in CATEGORIES], frameon=False,
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, handlelength=1.3, columnspacing=1.8)
    e = {k: runs["errors"][k]["category"] for k in CONFIGS}
    titles(fig, ax, headline("fig2", runs["split"]),
           f"Error types on the {runs['split']} set. A to C: invalid format {e['A']['invalid_format']} to "
           f"{e['C']['invalid_format']}, extra argument {e['A']['extra_argument']} to {e['C']['extra_argument']}, "
           f"missing argument {e['A']['missing_argument']} to {e['C']['missing_argument']}.")
    save(fig, out, "fig2_error_types")


# ---- fig 3 / 5: accuracy by subgroup -----------------------------------------------------------
def fig_groups(runs, out, grouping, unit, name, title):
    buckets = GROUP_ORDER[grouping]
    ids = {b: [i for i in runs["ids"] if groups_of(runs["samples"][i])[grouping] == b] for b in buckets}
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    w = 0.19
    for g, b in enumerate(buckets):
        for j, k in enumerate(CONFIGS):
            m, lo, hi = acc(runs, k, ids[b])
            x = g + (j - 1.5) * w
            ax.bar(x, m, width=w, **bar_style(k))
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
            ax.text(x, hi + 1.0, f"{m:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
            ax.text(x, -2.2, k, ha="center", va="top", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(buckets)), [f"\n{b} {unit if b == '1' else unit + 's'}  (n = {len(ids[b])})" for b in buckets],
                  fontsize=10, color=INK)
    ax.set_xlim(-0.55, len(buckets) - 0.45)
    pct_axis(ax)
    config_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, columnspacing=1.6)
    titles(fig, ax, title, f"Full-call accuracy on the {runs['split']} set by {unit} count. "
           "Error bars: 95% bootstrap CI (wider where n is small).")
    save(fig, out, name)


# ---- fig 4: training curve ---------------------------------------------------------------------
def fig_training(out, ckpt_dir):
    log = read_jsonl(ckpt_dir / "train_log.jsonl")
    evals = read_jsonl(ckpt_dir / "eval_log.jsonl")
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    sel = json.loads((ckpt_dir / "selected.json").read_text(encoding="utf-8")) if (ckpt_dir / "selected.json").exists() else None
    step = np.array([r["step"] for r in log])
    loss = np.array([r["loss"] for r in log])
    k = 20  # trailing mean over k optimizer steps
    smooth = np.array([loss[max(0, i - k + 1): i + 1].mean() for i in range(len(loss))])
    spe = cfg["steps_per_epoch"]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(step, loss, color="#d9d9d9", lw=0.7, label="Train loss, each step", zorder=1)
    ax.plot(step, smooth, color=HUE["base"], lw=2, solid_capstyle="round", label=f"Train loss, trailing mean of {k} steps", zorder=2)
    ax.plot([e["step"] for e in evals], [e["val_loss"] for e in evals], ls="none", marker="o", ms=9,
            mfc=HUE["lora"], mec="white", mew=2, label="Validation loss, end of epoch (300 samples)", zorder=3)
    for e in evals:
        ep_mean = np.mean([r["loss"] for r in log if r["epoch"] == e["epoch"]])
        mark = "  (selected)" if sel and sel["checkpoint"] == f"ep{e['epoch']}" else ""
        ax.annotate(f"epoch {e['epoch']}{mark}\nval {e['val_loss']:.4f}\ntrain mean {ep_mean:.4f}",
                    (e["step"], e["val_loss"]), xytext=(-10, 62), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8.5, color=INK, linespacing=1.3, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": GRID, "boxstyle": "round,pad=0.35", "alpha": 0.95},
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8, "shrinkB": 6})
    for e in range(1, cfg["args"]["epochs"]):
        ax.axvline(e * spe, color=GRID, lw=1, zorder=0)
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.4"])
    ax.minorticks_off()
    ax.set_ylim(0.008, 0.45)
    ax.set_xlim(0, step.max() + 4)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Optimizer step (effective batch {cfg['args']['eff_batch']}; {spe} steps = 1 epoch)")
    ax.set_ylabel("Cross-entropy on answer tokens (log scale)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.8, columnspacing=1.4)
    a = cfg["args"]
    titles(fig, ax, "Training converges; validation loss still falls in epoch 2",
           f"LoRA r = {a['rank']}, alpha = {a['alpha']}, lr = {a['lr']:g}, {cfg['n_train']:,} training samples, "
           f"{a['epochs']} epochs. Validation is measured only {len(evals)} times.")
    save(fig, out, "fig4_training_curve")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR / "lora_r8"))
    ap.add_argument("--only", nargs="*", default=None, help="e.g. fig1 fig4")
    ap.add_argument("--out", default=None, help="default: outputs/figures/<split>")
    args = ap.parse_args()
    out = Path(args.out) if args.out else FIGURE_DIR / args.split
    want = lambda f: not args.only or f in args.only  # noqa: E731
    runs = load_runs(args.split)
    if want("fig1"):
        fig_main(runs, out)
    if want("fig2"):
        fig_errors(runs, out)
    if want("fig3"):
        fig_groups(runs, out, "by_n_calls", "call", "fig3_by_n_calls", headline("fig3", args.split))
    if want("fig4"):
        fig_training(out, Path(args.checkpoint_dir))
    if want("fig5"):
        fig_groups(runs, out, "by_n_tools", "tool", "fig5_by_n_tools", headline("fig5", args.split))


if __name__ == "__main__":
    sys.exit(main())
