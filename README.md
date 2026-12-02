# Prompting vs. LoRA for function calling (Qwen3-1.7B, xLAM-60k)

**Status (A's part, done):** data cleaning, fixed splits, the shared prompt, and baselines A (0-shot) and B (3-shot)
on val, plus scoring, stats and figures. **Test is held out on purpose**: per the proposal it is touched once, in the
final 4-config eval (Stage 4). Why not run A / B on test now:
- **Same conditions:** the final table needs A–D on the same GPU in BF16. A CPU FP32 run now would have to be redone
  anyway, since precision alone can change greedy outputs.
- **Clean test:** running test only after LoRA is trained and its checkpoint is picked on val means no test number
  can influence a design choice.

Running A / B on test is one command each (see 3).

---

## 1. What each file does

```
fc/                      shared code: every script imports this, so all configs use the same logic
  data.py                clean xLAM, make splits, pick the 3 few-shot demos
  prompts.py             the one prompt format (inference AND LoRA training)
  parse.py               raw model text -> function call (strict / lenient)
  metrics.py             the 5 metrics from the proposal
scripts/
  prepare_data.py        Stage 1: check raw file hash, clean, split, pick demos, write manifest
  token_stats.py         prompt / answer lengths in tokens -> outputs/token_stats.json
  run_baseline.py        generate for A / B, and C / D with --adapter (resumable)
  score.py               per-sample scores + summary.json (with #tools / #args breakdown)
  error_breakdown.py     sort every miss into the proposal's 5 error types -> errors.jsonl
  paired_compare.py      two runs: exact McNemar + 95% bootstrap CIs
  dump_prompts.py        rebuild prompts.jsonl for a run and check token counts match
  make_figures.py        baseline figures -> outputs/figures/
tests/test_pipeline.py   unit tests (cleaning, parsing, prompts, metrics), 8/8 pass
data/raw/                xlam_function_calling_60k.json (not in repo, 92 MB; see 2.2)
data/splits/             train / val / test .jsonl, fewshot_demos.jsonl, manifest.json
outputs/<run>/           one folder per run (see below)
outputs/figures/         result figures
outputs/token_stats.json token length stats
outputs/_pilot/          speed / dtype / cache sanity checks, not results
```

Each run folder `outputs/<run>/` has:

| file | content |
|---|---|
| `config.json` | model, split, shots, demo ids, decoding, dtype, device, versions, system prompt |
| `prompts.jsonl` | the exact prompt text of every sample |
| `predictions.jsonl` | raw output, prompt / new token counts, time per sample |
| `scores.jsonl`, `summary.json` | per-sample and overall metrics |
| `errors.jsonl` | every miss with its error type, the output, gold and query |
| `manual_audit.json` | 0-shot only: hand labels for misses the auto types can't settle (M/S/G/K, see 4) |

`manifest.json` records the raw file hash, seed, how many records each filter dropped, per-split stats,
demo ids, and the sha256 of every split file.

---

## 2. Experiment design

### 2.1 Question and 2×2 setup

Does LoRA help Qwen3-1.7B with single-turn, single-call function calling, beyond what prompting gives?

| | 0-shot | 3-shot |
|---|---|---|
| base Qwen3-1.7B | **A** | **B** |
| + LoRA | **C** | **D** |

Only the adaptation method changes. Same model, splits, tool definitions, prompt, chat template and greedy decoding
everywhere. Main comparisons: A vs C and B vs D.

### 2.2 Data

Source: `Salesforce/xlam-function-calling-60k`. The HF repo is gated, so we downloaded the public copy
`lockon/xlam-function-calling-60k`. Its sha256 matches the official file byte for byte, and `prepare_data.py`
checks the hash every run. The raw file is not in the repo (too big); the splits are, so you only need it to
rerun `prepare_data.py`:

```powershell
huggingface-cli download lockon/xlam-function-calling-60k xlam_function_calling_60k.json --repo-type dataset --local-dir data/raw
```

Filters, in this order:

| step | dropped | left |
|---|---|---|
| raw | | 60,000 |
| answer is not exactly 1 call | 31,539 | |
| two tools share a name (answer ambiguous) | 140 | |
| answer function not in tool list / bad args / arg not in schema | 0 | 28,321 |
| duplicate query (lowercase + collapse spaces), keep lowest id | 1,474 | |
| duplicate query with **different** answers: drop the whole group | 357 | **26,490** clean pool |

- **Split:** shuffle once (seed 42), then cut train 3000 / val 300 / test 400. Queries are deduped first, so no query
  is in two splits; `prepare_data.py` asserts this, plus split sizes and that every gold function is in its tool list
  (the proposal's Stage 1 success checks). Rerunning gives identical file hashes.
- **No filter on tool count**, as the proposal says. Only 29–34% of samples have 1 candidate tool, the rest have 2–8,
  so tool selection is really tested. Mean tools ≈ 2.7, mean gold args ≈ 2.0.
- **Tools are shared across splits.** We split by query, not by tool, so 79% (val) / 81% (test) of gold functions
  also appear in train. The proposal lists this as a limitation; see 6.
- **"Required" params:** xLAM has no `required` field. A param counts as optional if its type says `optional` or it
  has a `default`.

### 2.3 Prompt and output format (`fc/prompts.py`)

- Messages: system prompt (task rules), then a user turn with `Available tools:` (one compact JSON schema per line,
  descriptions included) followed by `Query: ...`.
- The model must output a JSON array with exactly one call, `[{"name": ..., "arguments": {...}}]`, the same shape as
  xLAM `answers`. Per the proposal we don't use Qwen3's native tool-call template, so all 4 configs share one output
  format.
- Qwen3 chat template with `enable_thinking=False` (non-thinking mode).

### 2.4 Few-shot demos (`select_demos` in `fc/data.py`)

3 fixed demos from train, picked by rules instead of by model accuracy, so nothing is tuned on results:

| id | rule | what it shows |
|---|---|---|
| 6562 | D1: pick 1 tool out of 3+, one string arg | tool choice |
| 45573 | D2: 2+ args, one numeric | numbers without quotes |
| 49579 | D3: tool has an optional param the answer skips | don't add unasked defaults |

A demo's function is never the answer of a val sample. Ties go to the shortest demo. Demos add about 588 tokens
per prompt. Each demo is an earlier user/assistant turn.

### 2.5 Generation (`scripts/run_baseline.py`)

Greedy decoding, `max_new_tokens=512` (no output came close: answers are ≤ 262 tokens and 0 runs hit the cap).
dtype: BF16 on GPU, FP32 on CPU (BF16 on CPU was 2–3× slower). For few-shot, the shared system + demo prefix is
encoded once and its KV cache reused, which is about 2× faster with the same outputs. Runs can be resumed.

### 2.6 Metrics (`fc/metrics.py`, `fc/parse.py`)

| metric | definition |
|---|---|
| **full-call accuracy (main, Eq. 2) `full_correct`** | name and all args match. Key order ignored, **types kept** (5 ≠ "5" ≠ 5.0). Parsed from the **raw** output, so malformed output = wrong |
| JSON validity `json_valid` | raw output is a valid JSON array with exactly one `{name, arguments}` |
| schema compliance | function is in the tool list, every arg is in its schema with the right type, no required arg missing |
| tool accuracy (Eq. 1) | predicted function name = gold |
| arg F1 (Eq. 3) | F1 over (param, value) pairs, only on tool-correct samples; both empty = 1 |
| `full_correct_lenient` (extra) | full-call match after fixing small JSON slips (code fences, an extra `}`) |

Tool accuracy, arg F1 and schema compliance read the leniently parsed call (the proposal's "documented
normalization"), so format errors and content errors show up separately.

**Gold reference:** some xLAM schemas are wrong (e.g. lat/lng typed `int`), so even the gold answers pass schema
compliance only 99.0% (val) / 99.25% (test). `summary.json` stores this as `gold_schema_compliant`. Report it next to
the model numbers.

### 2.7 Stats and error analysis

- `paired_compare.py`: exact McNemar on discordant pairs plus 95% bootstrap CIs (10,000 resamples, seed 0) for each
  run's accuracy and for the paired difference.
- `summary.json`: breakdown by number of candidate tools (1 / 2–3 / 4+) and gold args (0–1 / 2 / 3+).
- `errors.jsonl`: `category` uses the proposal's 5 types (invalid_format, wrong_tool, missing_argument,
  extra_argument, wrong_value). `detail` is finer: `type_only` = right number, wrong type; `extra_arg_default` =
  added an arg equal to its default; `content_ok` = JSON broken but the call right.

---

## 3. How to run

```powershell
pip install -r requirements.txt        # GPU: CUDA torch + peft instead
$env:HF_HUB_OFFLINE = "1"              # after the model is downloaded once
python scripts/prepare_data.py         # optional: needs data/raw (2.2); hashes must match manifest.json
python tests/test_pipeline.py
python scripts/run_baseline.py --split val --shots 0          # A
python scripts/run_baseline.py --split val --shots 3          # B
python scripts/score.py outputs/base_val_0shot outputs/base_val_3shot
python scripts/error_breakdown.py outputs/base_val_0shot outputs/base_val_3shot
python scripts/paired_compare.py outputs/base_val_0shot outputs/base_val_3shot   # default metric: full_correct
python scripts/make_figures.py
```

C / D: `python scripts/run_baseline.py --split test --shots 0 --adapter <lora_dir>` (`--shots 3` for D). Runs are
named `lora_<split>_<k>shot` automatically, or set `--run-name`.
On a laptop CPU one val run takes about 1 h (≈13 s/sample). A GPU is much faster.

---

## 4. Results so far (val, 300 samples, CPU FP32, greedy)

| metric | A: 0-shot | B: 3-shot | paired test |
|---|---|---|---|
| **full-call accuracy (main)** | **70.7%** [65.3, 75.7] | **75.0%** [70.0, 80.0] | +4.3 [+1.0, +7.7], McNemar p = 0.015 |
| full-call, lenient (extra) | 74.0% | 75.0% | +1.0 [−1.7, +3.7], p = 0.61 |
| JSON validity | 94.7% | 100% | 16 vs 0 invalid, p < 0.0001 |
| schema compliance (gold: 99.0%) | 98.7% | 100% | |
| tool accuracy | 99.7% | 99.7% | |
| arg F1 | 0.860 | 0.861 | |
| full-call by gold args 0–1 / 2 / 3+ | 82.9 / 72.6 / 49.4 | 87.1 / 74.0 / 56.3 | |
| full-call by #tools 1 / 2–3 / 4+ | 70.0 / 74.8 / 65.9 | 74.0 / 75.7 / 75.3 | |

**Takeaways**
1. The base model already picks the right tool 99.7% of the time. Errors are almost all in the arguments.
2. 3-shot helps significantly on the main metric, but that gain is almost all **format**: invalid JSON goes 16 → 0.
   With JSON slips fixed, the gap is only +1.0 (not significant).
3. Harder calls fail more. 3+ args is about 50%, so that's where LoRA has the most room.
4. Pilot criterion from the proposal: 0-shot is far below 90%, so no Qwen3-0.6B extension is needed.

**Where the 88 zero-shot misses come from** (fig3). The auto error types were combined with a manual read of the
misses they couldn't settle (single annotator, reasons per id in `manual_audit.json`):

| bucket | n | meaning |
|---|---|---|
| broken JSON | 16 | invalid raw output |
| writing style only | 38 | 16 int vs float (`5.0` vs gold `5`), 6 filled a documented default, 16 case / punctuation / format |
| model really wrong | 21 | wrong value, missing or made-up arg, wrong tool |
| gold answer noisy | 9 | gold contradicts the query, or fills defaults the user never asked for |
| needs outside info | 4 | an ID / fact that isn't in the query |

Int vs float: 22 of the 23 affected params are declared `float` and the model writes `5.0`, but xLAM gold usually
writes `5`. In train, 55% of numeric gold values for float-declared params are ints. That's a dataset convention,
not a model error.

**Figures** (`outputs/figures/`, from `make_figures.py`):

| file | shows |
|---|---|
| `fig0_data_pipeline.png` | 60,000 → 28,321 → 26,490 → 3,700 |
| `fig1_metrics_0shot_vs_3shot.png` | all metrics, A vs B, with 95% CIs |
| `fig2_accuracy_by_n_args.png` | full-call accuracy by number of gold args |
| `fig3_zero_shot_error_sources.png` | where the 0-shot misses come from (table above) |

---

## 5. For B: LoRA training and running C / D

- **Training input = zero-shot format** (proposal). Exactly what inference sees:
  ```python
  from fc.prompts import build_messages, render, target_text
  prompt = render(tok, build_messages(sample))          # input, loss masked
  target = target_text(sample) + "<|im_end|>"           # loss only here
  ```
  Using `render` keeps the empty `<think></think>` block from non-thinking mode, so train and test inputs match
  token for token.
- **Lengths** (train, tokens): prompt mean 469, p99 1229, max 2259. Target mean 36, max 262. Prompt + target p99
  1270, max 2305. A max length of 2560 means nothing gets cut. The target is only about 7% of each sequence,
  so prompt masking matters a lot.
- **Proposal config:** BF16 base, frozen. LoRA on attention and MLP projections (q/k/v/o, gate/up/down), r = 8,
  α = 16, lr 2e-4, 2 epochs. Pick batch size / max length from the numbers above. Log train and val loss.
- **Checkpoint selection on val only.** Use `run_baseline.py --split val --adapter ...` and pick by `full_correct`.
  Touch test once, at the end.
- **Run C / D with the same script** (`--adapter`). Prompt, demos, template and decoding stay identical
  automatically.
- **What to expect:** LoRA will most likely learn xLAM's writing conventions first (ints for floats, no extra
  defaults, its string formats). That raises the main metric. To show real gains, compare error types (fig3
  buckets) before and after, not just the total.

---

## 6. Open decisions / things to watch

1. **Rerun A and B on the GPU.** The val numbers above are CPU FP32. BF16 vs FP32 can flip a greedy output (1 of 5
   in our check), so for the final table run A, B, C, D on test on the same GPU in BF16.
2. **Multiple testing:** the proposal has two primary comparisons (A vs C, B vs D). Suggest Holm or Bonferroni
   (α = 0.025 each).
3. **Supplementary metrics (proposal mentions default-aware):** suggest two extra views: numeric-equivalent (5 = 5.0)
   and default-aware (an omitted arg equal to its default counts as a match). They separate "learned the format"
   from "learned the task".
4. **Seen vs unseen functions:** 19% of test samples use a function that never appears in train. Reporting LoRA's gain on that
   subset is a cheap generalization check.
5. **Demo overlap:** 2 test samples (ids 12998, 16732) use a demo's function. Drop them once as a robustness check.
   None in val.
6. **Manual audit** has a single annotator. If it goes in the report, have someone else label a subset
   (e.g. 30 items) and report agreement.
7. Splits are frozen. If anything is rebuilt, the hashes must match `manifest.json`.

---

## 7. Dev notes

- Env: Python 3.11, torch 2.14.1, transformers 5.19.0, scipy, matplotlib (`requirements.txt`). Model:
  `Qwen/Qwen3-1.7B` from HF.
- Reproducibility: separate runs gave identical outputs on rechecked samples, and every run saves its config, prompts
  and raw outputs. `dump_prompts.py` confirms the saved prompts match the recorded token counts.
- Windows console shows garbled non-ASCII text: set `$env:PYTHONIOENCODING = "utf-8"`. The data itself is fine.
- `run_baseline.py --no-prefix-cache` turns off the few-shot cache (slower, same output). The cache needs
  `--batch-size 1`.
