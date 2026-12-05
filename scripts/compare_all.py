"""All final comparisons in one go -> outputs/comparisons/<split>/ (CSV + Markdown + JSON).

    python scripts/compare_all.py                  # test split, main metric (full_correct)
    python scripts/compare_all.py --split val
    python scripts/compare_all.py --metric full_correct_lenient

Writes:
  paired_tests.csv      4 planned comparisons: paired diff, 95% bootstrap CI, discordant pairs,
                        exact McNemar p, Holm-adjusted p  (+ the 2x2 interaction, not in the family)
  main_metrics.csv      every metric for A/B/C/D, full-call accuracy with its 95% bootstrap CI
  by_group.csv          full-call accuracy (+ CI) by gold call count / candidate tools / gold args
  paired_by_group.csv   the two LoRA comparisons inside each subgroup (exploratory, uncorrected)
  errors.csv            error-type counts for A/B/C/D
  report_tables.md      the same tables, ready to paste into the report
  compare_all.json      everything above, unrounded

Bootstrap: 10,000 resamples, seed 0 (fc/stats.py). No GPU, no model: reads outputs/runs/*/scores.jsonl.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.errors import CATEGORIES  # noqa: E402
from fc.metrics import GROUP_ORDER, groups_of  # noqa: E402
from fc.paths import COMPARISON_DIR  # noqa: E402
from fc.report import COMPARISONS, CONFIGS, LABEL, load_runs, vec  # noqa: E402
from fc.stats import bootstrap_ci, holm, interaction_ci, mcnemar_exact, paired_bootstrap  # noqa: E402

RATE_METRICS = (("full_correct", "Full-call accuracy (main)"), ("full_correct_lenient", "Full-call, lenient parse"),
                ("json_valid", "JSON valid"), ("count_correct", "Call count correct"),
                ("tool_correct", "Tool accuracy"), ("schema_compliant", "Schema compliant"))
F1_METRICS = (("arg_f1", "Argument F1 (tool-correct rows)"), ("call_f1", "Call F1"))
GROUPINGS = (("by_n_calls", "Gold calls"), ("by_n_tools", "Candidate tools"), ("by_n_args", "Gold arguments"))


def paired(runs, a, b, metric, ids=None):
    va, vb = vec(runs, a, metric, ids), vec(runs, b, metric, ids)
    out = {"from": a, "to": b, "n": len(va), "acc_from": sum(va) / len(va), "acc_to": sum(vb) / len(vb)}
    out.update(paired_bootstrap(va, vb))
    m = mcnemar_exact(va, vb)
    out.update(only_from=m["only_a"], only_to=m["only_b"], p=m["p"])
    return out


def compute(split: str, metric: str) -> dict:
    runs = load_runs(split)
    res = {"split": split, "metric": metric, "n": len(runs["ids"]),
           "runs": {k: d.name for k, d in runs["dirs"].items()}}

    tests = []
    for a, b, what in COMPARISONS:
        t = paired(runs, a, b, metric)
        t["what"] = what
        tests.append(t)
    for t, p in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = p
    res["paired_tests"] = tests
    res["interaction"] = interaction_ci(*(vec(runs, k, metric) for k in CONFIGS))

    res["metrics"] = {}
    for k in CONFIGS:
        s, m = runs["summary"][k], {}
        for key, _ in RATE_METRICS:
            v = [x for x in vec(runs, k, key) if x is not None]
            m[key] = {"value": sum(v) / len(v), "ci": bootstrap_ci(v)}
        for key, _ in F1_METRICS:
            v = [x for x in vec(runs, k, key) if x is not None]
            m[key] = {"value": sum(v) / len(v), "n": len(v)}
        for key in ("mean_prompt_tokens", "mean_new_tokens", "mean_sec_per_sample"):
            m[key] = {"value": s[key]}
        res["metrics"][k] = m

    res["by_group"], res["paired_by_group"] = {}, {}
    for g, _ in GROUPINGS:
        res["by_group"][g], res["paired_by_group"][g] = {}, {}
        for bucket in GROUP_ORDER[g]:
            ids = [i for i in runs["ids"] if groups_of(runs["samples"][i])[g] == bucket]
            cell = {"n": len(ids)}
            for k in CONFIGS:
                v = vec(runs, k, metric, ids)
                cell[k] = {"value": sum(v) / len(v), "ci": bootstrap_ci(v)}
            res["by_group"][g][bucket] = cell
            res["paired_by_group"][g][bucket] = [paired(runs, a, b, metric, ids) for a, b, _ in COMPARISONS[:2]]

    res["errors"] = {k: {"n_errors": runs["errors"][k]["n_errors"], "category": runs["errors"][k]["category"],
                         "detail": runs["errors"][k]["detail"]} for k in CONFIGS}
    return res


# ---- formatting --------------------------------------------------------------------------------
def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def signed(x, d=1):
    return f"{100 * x:+.{d}f}"


def fmt_p(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def tables(res: dict) -> dict:
    """name -> (header, rows) of display strings."""
    out = {}
    rows = [[f"{t['from']} -> {t['to']}", t["what"], pct(t["acc_from"]), pct(t["acc_to"]), signed(t["diff"]),
             f"[{signed(t['ci'][0])}, {signed(t['ci'][1])}]", t["only_from"], t["only_to"],
             fmt_p(t["p"]), fmt_p(t["p_holm"])] for t in res["paired_tests"]]
    out["paired_tests"] = (["Comparison", "Measures", "From (%)", "To (%)", "Diff (pt)", "95% CI (pt)",
                            "Only from right", "Only to right", "McNemar p", "Holm p"], rows)

    rows = []
    for key, name in RATE_METRICS:
        rows.append([name + " (%)"] + [pct(res["metrics"][k][key]["value"]) for k in CONFIGS])
        if key == "full_correct":
            rows.append(["  95% CI"] + ["[{}, {}]".format(*(pct(x) for x in res["metrics"][k][key]["ci"]))
                                         for k in CONFIGS])
    for key, name in F1_METRICS:
        rows.append([name] + [f"{res['metrics'][k][key]['value']:.3f}" for k in CONFIGS])
    for key, name in (("mean_prompt_tokens", "Mean prompt tokens"), ("mean_new_tokens", "Mean output tokens"),
                      ("mean_sec_per_sample", "Mean seconds / sample")):
        rows.append([name] + [str(res["metrics"][k][key]["value"]) for k in CONFIGS])
    out["main_metrics"] = (["Metric"] + [f"{k} ({LABEL[k]})" for k in CONFIGS], rows)

    rows = []
    for g, gname in GROUPINGS:
        for bucket, cell in res["by_group"][g].items():
            rows.append([gname, bucket, cell["n"]] + [
                "{} [{}, {}]".format(pct(cell[k]["value"]), *(pct(x) for x in cell[k]["ci"])) for k in CONFIGS])
    out["by_group"] = (["Grouping", "Bucket", "n"] + list(CONFIGS), rows)

    rows = []
    for g, gname in GROUPINGS:
        for bucket, ts in res["paired_by_group"][g].items():
            for t in ts:
                rows.append([gname, bucket, t["n"], f"{t['from']} -> {t['to']}", signed(t["diff"]),
                             f"[{signed(t['ci'][0])}, {signed(t['ci'][1])}]", t["only_from"], t["only_to"],
                             fmt_p(t["p"])])
    out["paired_by_group"] = (["Grouping", "Bucket", "n", "Comparison", "Diff (pt)", "95% CI (pt)",
                               "Only from right", "Only to right", "McNemar p (uncorrected)"], rows)

    rows = [[c] + [res["errors"][k]["category"][c] for k in CONFIGS] for c in CATEGORIES]
    rows.append(["total"] + [res["errors"][k]["n_errors"] for k in CONFIGS])
    out["errors"] = (["Error type"] + list(CONFIGS), rows)
    return out


def md_table(header, rows):
    lines = ["| " + " | ".join(map(str, header)) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def write(res: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    tabs = tables(res)
    for name, (header, rows) in tabs.items():
        with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    i = res["interaction"]
    md = [f"# Comparison tables: {res['split']} split (n = {res['n']}), metric `{res['metric']}`", "",
          "Generated by `python scripts/compare_all.py`. Bootstrap: 10,000 resamples, seed 0, percentile 95% CI. "
          "McNemar: exact two-sided binomial test on the discordant pairs. Holm: over the four comparisons below.", "",
          "Runs: " + ", ".join(f"{k} = `{v}`" for k, v in res["runs"].items()), "",
          "## Paired comparisons", "", md_table(*tabs["paired_tests"]), "",
          f"2x2 interaction (D - B) - (C - A): {signed(i['diff'])} pt, 95% CI [{signed(i['ci'][0])}, "
          f"{signed(i['ci'][1])}]. Supplementary, not in the Holm family.", "",
          "## All metrics", "", md_table(*tabs["main_metrics"]), "",
          "## Accuracy by subgroup (value [95% CI], %)", "", md_table(*tabs["by_group"]), "",
          "## LoRA effect inside each subgroup", "",
          "Exploratory: these p-values are not corrected for multiple testing and the subgroups are small.", "",
          md_table(*tabs["paired_by_group"]), "",
          "## Error types (count of wrong samples, one type per sample)", "", md_table(*tabs["errors"]), ""]
    (out_dir / "report_tables.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "compare_all.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return tabs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--metric", default="full_correct", help="a 0/1 column of scores.jsonl")
    ap.add_argument("--out", default=None, help="default: outputs/comparisons/<split>")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else COMPARISON_DIR / args.split
    res = compute(args.split, args.metric)
    tabs = write(res, out_dir)
    print(md_table(*tabs["paired_tests"]))
    i = res["interaction"]
    print(f"\ninteraction (D-B)-(C-A): {signed(i['diff'])} pt [{signed(i['ci'][0])}, {signed(i['ci'][1])}]")
    print(f"\nwrote {out_dir}/: " + ", ".join(f"{k}.csv" for k in tabs) + ", report_tables.md, compare_all.json")


if __name__ == "__main__":
    main()
