"""Data-scale ablation: tables and figures for LoRA trained on 500 / 1,000 / 3,000 / 6,000 / 12,000 examples.

    python scripts/scale_analysis.py              # tables -> outputs/comparisons/scale/, figures -> outputs/figures/scale/
    python scripts/scale_analysis.py --no-figures

All systems are 0-shot and scored on the same 1,000 test examples, so every comparison is paired.
Reference systems: A = base model 0-shot, B = base model 3-shot (the few-shot baseline).
The 3,000-example run is the main-experiment LoRA model (C).

Tables (CSV + one Markdown file + one JSON with everything):
  scale_main          per size: full-call accuracy + CI, component metrics, selected epoch, training minutes
  scale_paired        paired tests: adjacent sizes, each size vs A, each size vs B (exact McNemar, bootstrap CI, Holm per family)
  scale_fit           accuracy = a + b*log2(n): points per doubling with bootstrap CI; gain per 1,000 added examples
  scale_by_group      accuracy by number of gold calls / candidate tools / gold arguments, per size
  scale_gain_by_group gain over the base model in each group, and hardest-minus-easiest difference in gains
  scale_errors        error categories (one per wrong example) per size
  scale_flips         per-example changes between adjacent sizes; examples wrong at every size

Statistics as in the rest of the project: percentile bootstrap, 10,000 resamples, seed 0. No GPU needed.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split  # noqa: E402
from fc.errors import CATEGORIES  # noqa: E402
from fc.io import read_jsonl  # noqa: E402
from fc.metrics import GROUP_ORDER, groups_of  # noqa: E402
from fc.paths import CHECKPOINT_DIR, COMPARISON_DIR, FIGURE_DIR, RUNS_DIR  # noqa: E402
from fc.stats import N_BOOT, SEED, bootstrap_ci, holm, mcnemar_exact, paired_bootstrap  # noqa: E402

SIZES = (500, 1000, 3000, 6000, 12000)
RUN = {n: f"lora_test_0shot_n{n}" for n in SIZES} | {3000: "lora_test_0shot"}
CKPT = {n: f"lora_r8_n{n}" for n in SIZES} | {3000: "lora_r8"}
REF = {"A": "base_test_0shot", "B": "base_test_3shot"}
SYSTEMS = ("A", "B") + SIZES                    # keys used everywhere below
METRICS = ("json_valid", "count_correct", "tool_correct", "full_correct")
GROUPS = ("by_n_calls", "by_n_tools", "by_n_args")


def name(k) -> str:
    return {"A": "Base, 0-shot", "B": "Base, 3-shot"}.get(k) or f"LoRA, n={k:,}"


def load() -> dict:
    samples = {r["id"]: r for r in load_split("test")}
    ids = list(samples)
    out = {"ids": ids, "samples": samples, "scores": {}, "summary": {}, "errors": {}, "err_rows": {}, "config": {}}
    hashes = set()
    for k in SYSTEMS:
        d = RUNS_DIR / (REF.get(k) or RUN[k])
        by_id = {s["id"]: s for s in read_jsonl(d / "scores.jsonl")}
        assert set(by_id) == set(ids), f"{d.name}: scores.jsonl does not cover exactly the test split"
        out["scores"][k] = [by_id[i] for i in ids]
        out["summary"][k] = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        out["errors"][k] = json.loads((d / "errors_summary.json").read_text(encoding="utf-8"))
        out["err_rows"][k] = {e["id"]: e for e in read_jsonl(d / "errors.jsonl")}
        cfg = out["config"][k] = json.loads((d / "config.json").read_text(encoding="utf-8"))
        hashes.add(cfg["split_sha256"])
        assert cfg["shots"] == (3 if k == "B" else 0), d.name
        n_ok = sum(s["full_correct"] for s in out["scores"][k])
        assert len(ids) - n_ok == out["errors"][k]["n_errors"] == len(out["err_rows"][k]), f"{d.name}: stale errors"
    assert len(hashes) == 1, "runs used different test files"
    return out


def vec(runs, k, metric="full_correct", idx=None) -> np.ndarray:
    v = np.array([float(s[metric]) if s[metric] is not None else np.nan for s in runs["scores"][k]])
    return v if idx is None else v[idx]


def group_index(runs) -> dict:
    """breakdown -> bucket -> positions (into runs['ids'])."""
    out = {g: {b: [] for b in GROUP_ORDER[g]} for g in GROUPS}
    for pos, i in enumerate(runs["ids"]):
        gs = groups_of(runs["samples"][i])
        for g in GROUPS:
            out[g][gs[g]].append(pos)
    return {g: {b: np.array(p) for b, p in d.items()} for g, d in out.items()}


def pct(x, d=1):
    return round(100 * float(x), d)


# ---------------------------------------------------------------- tables
def table_main(runs) -> list[dict]:
    rows = []
    for k in SYSTEMS:
        s, v = runs["summary"][k], vec(runs, k)
        row = {"system": name(k), "n_train": 0 if k in REF else k, "full_call_acc": pct(v.mean()),
               "ci_lo": pct(bootstrap_ci(v)[0]), "ci_hi": pct(bootstrap_ci(v)[1]),
               "json_valid": pct(s["json_valid"]), "count_correct": pct(s["count_correct"]),
               "tool_correct": pct(s["tool_correct"]), "arg_f1": pct(s["arg_f1"]), "call_f1": pct(s["call_f1"]),
               "n_errors": runs["errors"][k]["n_errors"], "gpu": runs["config"][k]["gpu"],
               "selected_epoch": "", "val_full_call_acc": "", "train_minutes": "", "train_steps": ""}
        if k not in REF:
            ck = CHECKPOINT_DIR / CKPT[k]
            sel = json.loads((ck / "selected.json").read_text(encoding="utf-8"))
            best = next(c for c in sel["candidates"] if c["checkpoint"] == sel["checkpoint"])
            row.update(selected_epoch=sel["checkpoint"], val_full_call_acc=pct(best["full_correct"]),
                       train_minutes=json.loads((ck / "memory.json").read_text(encoding="utf-8"))["total_minutes"],
                       train_steps=json.loads((ck / "config.json").read_text(encoding="utf-8"))["total_steps"])
        rows.append(row)
    return rows


def table_paired(runs) -> list[dict]:
    fams = {"adjacent sizes": [(SIZES[i], SIZES[i + 1]) for i in range(len(SIZES) - 1)],
            "vs base 0-shot (A)": [("A", n) for n in SIZES],
            "vs base 3-shot (B)": [("B", n) for n in SIZES]}
    rows = []
    for fam, pairs in fams.items():
        block = []
        for a, b in pairs:
            va, vb = vec(runs, a), vec(runs, b)
            pb, mc = paired_bootstrap(va, vb), mcnemar_exact(va.astype(bool), vb.astype(bool))
            block.append({"family": fam, "from": name(a), "to": name(b), "diff_pt": pct(pb["diff"]),
                          "ci_lo": pct(pb["ci"][0]), "ci_hi": pct(pb["ci"][1]),
                          "fixed": mc["only_b"], "broken": mc["only_a"], "p": mc["p"]})
        for r, h in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = h
        rows += block
    return rows


def table_fit(runs) -> dict:
    """acc = a + b*log2(n) over the five LoRA sizes; bootstrap over test examples (same resample for all sizes)."""
    x = np.log2(np.array(SIZES, float))
    m = np.stack([vec(runs, n) for n in SIZES])                       # sizes x examples
    slope = lambda acc: np.polyfit(x, acc, 1)[0]                      # noqa: E731
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, m.shape[1], (N_BOOT, m.shape[1]))
    boots = np.array([slope(m[:, i].mean(axis=1)) for i in idx])
    acc = m.mean(axis=1)
    a, b = np.polyfit(x, acc, 1)[::-1]
    resid = acc - (a + b * x)
    steps = []
    for i in range(len(SIZES) - 1):
        n0, n1, d = SIZES[i], SIZES[i + 1], acc[i + 1] - acc[i]
        steps.append({"from": n0, "to": n1, "gain_pt": pct(d), "doublings": round(float(np.log2(n1 / n0)), 2),
                      "gain_per_doubling_pt": pct(d / np.log2(n1 / n0), 2),
                      "gain_per_1000_added_pt": pct(d / ((n1 - n0) / 1000), 2)})
    return {"slope_pt_per_doubling": pct(b, 2), "slope_ci": [pct(np.percentile(boots, 2.5), 2), pct(np.percentile(boots, 97.5), 2)],
            "intercept_pt": pct(a, 2), "max_abs_residual_pt": pct(np.abs(resid).max(), 2),
            "residuals_pt": {n: pct(r, 2) for n, r in zip(SIZES, resid)}, "steps": steps}


def table_by_group(runs, gi) -> list[dict]:
    rows = []
    for g in GROUPS:
        for b in GROUP_ORDER[g]:
            idx = gi[g][b]
            for k in SYSTEMS:
                v = vec(runs, k, idx=idx)
                lo, hi = bootstrap_ci(v)
                rows.append({"breakdown": g, "group": b, "n": len(idx), "system": name(k),
                             "full_call_acc": pct(v.mean()), "ci_lo": pct(lo), "ci_hi": pct(hi),
                             "tool_correct": pct(vec(runs, k, "tool_correct", idx).mean()),
                             "count_correct": pct(vec(runs, k, "count_correct", idx).mean())})
    return rows


def table_gain_by_group(runs, gi) -> list[dict]:
    """Gain over the base model (A) per group, and (hardest group gain) - (easiest group gain).
    Groups are disjoint sets of examples, so the difference of gains is bootstrapped by resampling each group separately."""
    rows = []
    rng = np.random.default_rng(SEED)
    for g in GROUPS:
        easy, hard = GROUP_ORDER[g][0], GROUP_ORDER[g][-1]
        for n in SIZES:
            d = {b: vec(runs, n, idx=gi[g][b]) - vec(runs, "A", idx=gi[g][b]) for b in GROUP_ORDER[g]}
            for b in GROUP_ORDER[g]:
                pb = paired_bootstrap(vec(runs, "A", idx=gi[g][b]), vec(runs, n, idx=gi[g][b]))
                rows.append({"breakdown": g, "group": b, "n": len(gi[g][b]), "system": name(n),
                             "gain_vs_base_pt": pct(pb["diff"]), "ci_lo": pct(pb["ci"][0]), "ci_hi": pct(pb["ci"][1])})
            bh = d[hard][rng.integers(0, len(d[hard]), (N_BOOT, len(d[hard])))].mean(axis=1)
            be = d[easy][rng.integers(0, len(d[easy]), (N_BOOT, len(d[easy])))].mean(axis=1)
            diff = bh - be
            rows.append({"breakdown": g, "group": f"{hard} minus {easy}", "n": "", "system": name(n),
                         "gain_vs_base_pt": pct(d[hard].mean() - d[easy].mean()),
                         "ci_lo": pct(np.percentile(diff, 2.5)), "ci_hi": pct(np.percentile(diff, 97.5))})
    return rows


def table_errors(runs) -> list[dict]:
    return [{"system": name(k), "n_errors": runs["errors"][k]["n_errors"],
             **{c: runs["errors"][k]["category"].get(c, 0) for c in CATEGORIES}} for k in SYSTEMS]


def table_flips(runs, gi) -> dict:
    chain = ("A",) + SIZES
    wrong = np.stack([~vec(runs, k).astype(bool) for k in chain])
    steps = []
    for i in range(len(chain) - 1):
        a, b = wrong[i], wrong[i + 1]
        steps.append({"from": name(chain[i]), "to": name(chain[i + 1]), "fixed": int((a & ~b).sum()),
                      "broken": int((~a & b).sum()), "still_wrong": int((a & b).sum()), "still_right": int((~a & ~b).sum())})
    always = wrong.all(axis=0)                       # wrong for the base model and at every LoRA size
    never = (~wrong).all(axis=0)
    ids = np.array(runs["ids"])
    last = runs["err_rows"][SIZES[-1]]
    cats = {c: 0 for c in CATEGORIES}
    for i in ids[always]:
        cats[last[int(i)]["category"]] += 1
    lora_wrong = wrong[1:].all(axis=0)
    by_calls = {b: {"n": int(len(p)), "always_wrong": int(always[p].sum()), "share_pct": pct(always[p].mean())}
                for b, p in gi["by_n_calls"].items()}
    # of the errors left at the largest size, how many were already wrong for the base model?
    wl = wrong[-1]
    return {"steps": steps, "always_wrong": int(always.sum()), "always_right": int(never.sum()),
            "wrong_at_every_lora_size": int(lora_wrong.sum()),
            "always_wrong_category_at_largest": cats, "always_wrong_by_n_calls": by_calls,
            "errors_at_largest": int(wl.sum()), "errors_at_largest_also_wrong_for_base": int((wl & wrong[0]).sum()),
            "errors_at_largest_new_vs_base": int((wl & ~wrong[0]).sum()),
            "always_wrong_ids": [int(i) for i in ids[always]]}


# ---------------------------------------------------------------- output
def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(rows: list[dict], cols=None) -> str:
    cols = cols or list(rows[0])
    fmt = lambda v: f"{v:.2g}" if isinstance(v, float) and 0 < abs(v) < 1e-3 else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    runs = load()
    gi = group_index(runs)
    out = COMPARISON_DIR / "scale"
    out.mkdir(parents=True, exist_ok=True)
    t = {"main": table_main(runs), "paired": table_paired(runs), "fit": table_fit(runs),
         "by_group": table_by_group(runs, gi), "gain_by_group": table_gain_by_group(runs, gi),
         "errors": table_errors(runs), "flips": table_flips(runs, gi)}
    for k in ("main", "paired", "by_group", "gain_by_group", "errors"):
        write_csv(out / f"scale_{k}.csv", t[k])
    write_csv(out / "scale_fit.csv", t["fit"]["steps"])
    write_csv(out / "scale_flips.csv", t["flips"]["steps"])
    (out / "scale_analysis.json").write_text(json.dumps(t, indent=2, ensure_ascii=False), encoding="utf-8")
    f = t["fit"]
    md = ["# Data-scale ablation (test, n = 1,000, 0-shot)", "", "## Main", md_table(t["main"]), "",
          "## Paired tests (Holm within each family)", md_table(t["paired"]), "",
          f"## Log-linear fit\nAccuracy = {f['intercept_pt']} + {f['slope_pt_per_doubling']} x log2(n) points; "
          f"95% CI of the slope {f['slope_ci']}; largest residual {f['max_abs_residual_pt']} pt.", "",
          md_table(f["steps"]), "", "## By group", md_table(t["by_group"]), "",
          "## Gain over the base model by group", md_table(t["gain_by_group"]), "",
          "## Error categories", md_table(t["errors"]), "", "## Per-example changes", md_table(t["flips"]["steps"]), "",
          f"Wrong for the base model and at every LoRA size: {t['flips']['always_wrong']}; "
          f"right everywhere: {t['flips']['always_right']}.", ""]
    (out / "scale_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", out)
    if not args.no_figures:
        figures(runs, gi, t)


# ---------------------------------------------------------------- figures
def figures(runs, gi, t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
    ERR_COLOR = dict(zip(CATEGORIES, (BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN)))
    ERR_NAME = {"invalid_format": "Invalid format", "wrong_call_count": "Wrong call count", "wrong_tool": "Wrong tool",
                "missing_argument": "Missing argument", "extra_argument": "Extra argument", "wrong_value": "Wrong argument value"}
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "Inter", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "ytick.left": False, "xtick.bottom": False, "figure.dpi": 150, "pdf.fonttype": 42})
    out = FIGURE_DIR / "scale"
    out.mkdir(parents=True, exist_ok=True)
    X = np.arange(len(SIZES)) + 1.0                         # ordinal positions; 0 is the base model
    TICKS = ["Base\n(no training)"] + [f"{n:,}" for n in SIZES]

    def save(fig, nm):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{nm}.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
        plt.close(fig)
        print("wrote", out / f"{nm}.png", "(+ .pdf)")

    def frame(ax, lo, hi, step, ylabel):
        ax.set_ylim(lo, hi)
        ax.set_yticks(np.arange(lo, hi + 1e-9, step))
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(SIZES) + 1))
        ax.set_xticklabels(TICKS)
        ax.set_xlim(-0.5, len(SIZES) + 0.5)
        ax.set_xlabel("LoRA training examples")

    def ci(k, idx=None, metric="full_correct"):
        v = vec(runs, k, metric, idx)
        lo, hi = bootstrap_ci(v)
        return 100 * v.mean(), 100 * lo, 100 * hi

    # fig S1: accuracy vs training size, with the two base-model baselines
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    pts = [ci(n) for n in SIZES]
    m, lo, hi = map(np.array, zip(*pts))
    ax.fill_between(X, lo, hi, color=ORANGE, alpha=0.15, lw=0)
    ax.plot(X, m, color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.5, label="LoRA, 0-shot", zorder=3)
    for x, y in zip(X, m):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    for k, ls, lab in (("B", (0, (5, 3)), "Base, 3-shot"), ("A", (0, (1.5, 2)), "Base, 0-shot")):
        y = ci(k)[0]
        ax.plot([-0.5, len(SIZES) + 0.5], [y, y], color=BLUE, lw=1.6, ls=ls, label=lab, zorder=2)
        ax.annotate(f"{lab}: {y:.1f}", (len(SIZES) + 0.45, y), xytext=(0, 4 if k == "B" else -11),
                    textcoords="offset points", ha="right", fontsize=9, color=BLUE)
    frame(ax, 60, 90, 5, "Full-call accuracy (%)")
    ax.set_xlim(0.5, len(SIZES) + 0.5)
    ax.set_xticks(X)
    ax.set_xticklabels([f"{n:,}" for n in SIZES])
    ax.legend(frameon=False, loc="upper left", handlelength=2.6)
    save(fig, "figS1_accuracy_vs_train_size")

    # fig S2: by number of gold calls
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for b, col, mk, dx in zip(GROUP_ORDER["by_n_calls"], (BLUE, ORANGE, GREEN), ("o", "s", "^"), (-0.09, 0.0, 0.09)):
        idx = gi["by_n_calls"][b]
        b0 = ci("A", idx)
        pts = [ci(n, idx) for n in SIZES]
        m, lo, hi = map(np.array, zip(*pts))
        ax.errorbar([dx], [b0[0]], yerr=[[b0[0] - b0[1]], [b0[2] - b0[0]]], color=col, marker=mk, ms=7, mfc="white",
                    mew=1.8, capsize=3, lw=1.2, zorder=3)
        ax.errorbar(X + dx, m, yerr=[m - lo, hi - m], color=col, marker=mk, ms=7, mec="white", mew=1.2, capsize=3, lw=2,
                    elinewidth=1.2, label=f"{b} call{'s' if b != '1' else ''} (n = {len(idx)})", zorder=3)
        ax.plot([dx, 1 + dx], [b0[0], m[0]], color=col, lw=1.2, ls=(0, (2, 2)), zorder=2)
    frame(ax, 40, 100, 10, "Full-call accuracy (%)")
    ax.legend(frameon=False, loc="lower right", title="Gold calls per request", alignment="left")
    save(fig, "figS2_by_n_calls")

    # fig S3: component metrics (how much of each kind of error is left)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    series = (("json_valid", "Valid JSON", BLUE, "o"), ("tool_correct", "Correct tool names", GREEN, "s"),
              ("arg_f1", "Argument F1", YELLOW, "D"), ("full_correct", "Full-call accuracy", ORANGE, "^"))
    for key, lab, col, mk in series:
        ys = [100 * np.nanmean(vec(runs, k, key)) for k in ("A",) + SIZES]
        ax.plot([0, 1], ys[:2], color=col, lw=1.2, ls=(0, (2, 2)), zorder=2)
        ax.plot(X, ys[1:], color=col, lw=2, marker=mk, ms=6.5, mec="white", mew=1.2, label=lab, zorder=3)
        ax.plot([0], ys[:1], color=col, marker=mk, ms=6.5, mfc="white", mew=1.8, ls="none", zorder=3)
        dy_r = {"json_valid": 3, "tool_correct": -9}.get(key, -3)
        dy_l = {"json_valid": -10, "tool_correct": 4}.get(key, -3)
        ax.annotate(f"{ys[-1]:.1f}", (X[-1], ys[-1]), xytext=(8, dy_r), textcoords="offset points", fontsize=9, color=INK)
        ax.annotate(f"{ys[0]:.1f}", (0, ys[0]), xytext=(-8, dy_l), textcoords="offset points", fontsize=9, color=INK, ha="right")
    frame(ax, 65, 101, 5, "Score (%)")
    ax.set_xlim(-0.75, len(SIZES) + 0.75)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "figS3_component_metrics")

    # fig S4: error categories per size (one label per wrong example; denominators are all 1,000)
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    keys = ("A",) + SIZES
    bottom = np.zeros(len(keys))
    for c in CATEGORIES:
        h = np.array([runs["errors"][k]["category"].get(c, 0) for k in keys], float)
        ax.bar(np.arange(len(keys)), h, 0.62, bottom=bottom, color=ERR_COLOR[c], edgecolor="white", lw=1.5, label=ERR_NAME[c])
        for x, (y0, hh) in enumerate(zip(bottom, h)):
            if hh >= 12:
                ax.text(x, y0 + hh / 2, f"{int(hh)}", ha="center", va="center", fontsize=8.5,
                        color=INK if c == "missing_argument" else "white")
        bottom += h
    for x, tot in enumerate(bottom):
        ax.text(x, tot + 5, f"{int(tot)}", ha="center", fontsize=9.5, fontweight="bold", color=INK)
    frame(ax, 0, 350, 50, "Wrong test examples (of 1,000)")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "figS4_error_types")

    # fig S5: by candidate tools and by gold arguments (two panels, shared y)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, g, ttl, unit in ((axes[0], "by_n_tools", "Candidate tools in the prompt", "tool"),
                             (axes[1], "by_n_args", "Arguments in the gold answer", "argument")):
        for b, col, mk in zip(GROUP_ORDER[g], (BLUE, ORANGE, GREEN), ("o", "s", "^")):
            idx = gi[g][b]
            ys = [ci(k, idx)[0] for k in ("A",) + SIZES]
            ax.plot([0, 1], ys[:2], color=col, lw=1.2, ls=(0, (2, 2)))
            ax.plot(X, ys[1:], color=col, lw=2, marker=mk, ms=6.5, mec="white", mew=1.2, label=f"{b} (n = {len(idx)})")
            ax.plot([0], ys[:1], color=col, marker=mk, ms=6.5, mfc="white", mew=1.8, ls="none")
        frame(ax, 50, 100, 10, "Full-call accuracy (%)" if ax is axes[0] else "")
        ax.set_xticklabels(["Base"] + [f"{n // 1000}k" if n >= 1000 else str(n) for n in SIZES])
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, title=ttl, columnspacing=1.0, handlelength=1.6, fontsize=9, title_fontsize=9.5)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "figS5_by_tools_and_args")


if __name__ == "__main__":
    main()
