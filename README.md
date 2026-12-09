# Prompting 还是 LoRA？—— 小模型函数调用对比实验

COMP 576 课程项目。成员：Xin You、Sara Linden、Yuan Wang

> ### 🆕 更新：数据量消融实验的训练集（500 / 1000 / 3000 / 6000 / 12000）
>
> **位置：** `data/splits/scale/`
>
> | 文件 | 条数 | 1-call / 2-call / 3+-call | 来源 |
> |---|---:|---|---|
> | `train_n500.jsonl` | 500 | 237 / 212 / 51 | 原 train 的子集 |
> | `train_n1000.jsonl` | 1,000 | 474 / 424 / 102 | 原 train 的子集 |
> | `train_n3000.jsonl` | 3,000 | 1,423 / 1,271 / 306 | 与 `data/splits/train.jsonl` 完全相同（主实验） |
> | `train_n6000.jsonl` | 6,000 | 2,846 / 2,542 / 612 | 原 train + 3,000 条新样本 |
> | `train_n12000.jsonl` | 12,000 | 5,692 / 5,085 / 1,223 | 原 train + 9,000 条新样本 |
> | `manifest.json` | | | 各集合的分组计数和文件哈希 |
>
> - **嵌套：** 500 ⊂ 1000 ⊂ 3000 ⊂ 6000 ⊂ 12000，固定随机种子 42。
> - **分层：** 和主实验的划分用同一套规则（按调用个数分层），各集合的 1 / 2 / 3+ 调用比例都约为 47% / 42% / 10%。
> - **没有泄漏：** 新样本来自清洗后的数据池，不包含 val/test 的任何样本或重复问题。val、test 和 3 个示例都没有改动，结果可以直接和 A/B/C/D 比较。
> - **长度检查：** 所有样本都在训练长度上限（4,096 token）以内，最长 2,286。
> - **重新生成：** 运行 `python preprocess/make_scale_splits.py`（需要 `data/raw/` 里的原始数据）。检查脚本是 `python tests/test_scale_splits.py`。
>
> **如何用这些数据训练**（以 500 为例，其他大小把 `n500` 换成 `n1000` / `n6000` / `n12000`）：
>
> ```bash
> # 1. 训练：超参数和主实验相同，只用 --train-file 换训练集
> python training/train_lora.py --out outputs/checkpoints/lora_r8_n500 \
>     --train-file data/splits/scale/train_n500.jsonl --micro-batch 4 --grad-ckpt
>
> # 2. 每个 epoch 在 val 上推理并打分（--checkpoint 带上 n500_ 前缀，避免覆盖主实验的运行）
> python inference/run_inference.py --split val --shots 0 --adapter outputs/checkpoints/lora_r8_n500/ep1 --checkpoint n500_ep1
> python inference/run_inference.py --split val --shots 0 --adapter outputs/checkpoints/lora_r8_n500/ep2 --checkpoint n500_ep2
> python evaluation/score.py outputs/runs/lora_val_0shot_n500_ep1 outputs/runs/lora_val_0shot_n500_ep2
>
> # 3. 按主实验的规则选 checkpoint（--prefix 和上一步的前缀一致）
> python training/select_checkpoint.py outputs/checkpoints/lora_r8_n500 --prefix n500_
>
> # 4. 用选中的 checkpoint 在 test 上只跑一次
> SEL=$(python -c "import json;print(json.load(open('outputs/checkpoints/lora_r8_n500/selected.json'))['path'])")
> python inference/run_inference.py --split test --shots 0 --adapter $SEL --checkpoint n500
> python evaluation/score.py outputs/runs/lora_test_0shot_n500
> python evaluation/error_breakdown.py outputs/runs/lora_test_0shot_n500
> ```
>
> - `--train-file` 不加时默认使用 `data/splits/train.jsonl`，主实验不受影响。
> - 3000 的结果直接用主实验的 `lora_r8`（C），不用重新训练。
> - 超参数固定（2 个 epoch，lr 2e-4），所以训练步数随数据量变化：500 条约 64 步，12,000 条约 1,500 步（A100 上约 45 分钟）。

我们用 **Qwen3-1.7B** 在 **xLAM-60k** 数据集上做函数调用（function calling），比较两种让模型适应任务的方法：
**提示（few-shot prompting）** 和 **LoRA 微调**。

任务是**单轮（single-turn）**：给模型一个用户问题和若干候选工具，模型一次性输出要调用的函数。
需要调用的函数可以是 1 个，也可以是多个（并行调用）。

---

## 1. 实验设计

2×2 设计，只改变“是否微调”和“是否给示例”两个因素，其余全部相同：

|  | 0-shot（无示例） | 3-shot（3 个示例） |
|---|---|---|
| 原始 Qwen3-1.7B | **A** | **B** |
| + LoRA 微调 | **C** | **D** |

四个配置都使用相同的模型、数据划分、工具定义、系统提示、对话模板，采用贪心解码，并关闭 Qwen3 的 thinking 模式。
所有正式结果都在同一块 GPU（A100 80GB）上用 BF16 跑出。

### 数据

| 项目 | 内容 |
|---|---|
| 来源 | xLAM-60k（60,000 条），清洗后剩 57,644 条 |
| 清洗规则 | 去掉工具名重复、调用里有完全相同的重复调用、参数值为占位符（如 `<name>`）的样本，以及问题文本重复的样本 |
| 划分 | train 3,000 / val 300 / test 1,000，随机种子 42 |
| 分层 | 按“标准答案中的调用个数”（1/2/3/4/5+）分层抽样，各集合的比例与原始数据一致（约 47% / 42% / 8% / 2% / 1%） |
| 3 个示例 | 从 train 中按固定规则挑选。它们用到的函数不会出现在 val/test 的标准答案里，避免泄漏 |

### LoRA 设置

r=8，alpha=16，dropout 0.05，作用于全部 7 个投影层（q/k/v/o/gate/up/down）。
学习率 2e-4（3% 预热后线性下降），等效 batch 16，训练 2 个 epoch，梯度裁剪 1.0，只对答案部分的 token 计算 loss。

- 可训练参数 871 万，占全部参数的 0.5%。adapter 文件 33 MB。
- 在 A100 上训练 10.6 分钟，显存峰值 19.9 GB（开启梯度检查点、micro-batch 4，可以在 24 GB 的 L4 上运行）。
- **checkpoint 选择规则在训练前就定好**：选 C 在 val 上准确率最高的 epoch。结果选了 ep2（82.0% 对 81.0%），D 直接沿用这个 checkpoint。

### 评价指标

模型输出一个 JSON 数组。比较时把调用当作**多重集合**，不看顺序。

| 指标 | 含义 |
|---|---|
| **full-call accuracy（主指标）** | 全部调用的函数名和参数都与标准答案一致，才算对 |
| full-call lenient | 用宽松解析（允许多余文字、代码块包裹等）后的全对率 |
| JSON valid | 输出能被严格解析为合法 JSON |
| call count correct | 调用个数正确 |
| tool accuracy | 调用的函数名（多重集合）正确 |
| argument F1 | 先用匈牙利算法把预测和标准答案的调用一一配对，再算参数级别的 F1 |
| call F1 | 调用级别的 F1（一个调用的名字和参数完全正确才算命中） |
| schema compliant | 输出是否符合工具定义（必填参数齐全、没有未定义的参数） |

统计检验：配对 McNemar 精确检验，95% bootstrap 置信区间（10,000 次重采样，种子 0），4 个比较用 Holm 方法校正。

---

## 2. 结果

### 2.1 Test 集（1,000 条，主结果）

| 指标 | A 原始 0-shot | B 原始 3-shot | C LoRA 0-shot | D LoRA 3-shot |
|---|---:|---:|---:|---:|
| **full-call accuracy** | 69.6% | 70.9% | **80.7%** | 80.0% |
| 95% 置信区间 | [66.8, 72.4] | [68.2, 73.7] | [78.3, 83.1] | [77.5, 82.4] |
| full-call lenient | 71.8% | 72.4% | 80.7% | 80.0% |
| JSON valid | 95.8% | 96.1% | 99.7% | 99.5% |
| call count correct | 97.3% | 96.4% | 99.0% | 98.5% |
| tool accuracy | 96.6% | 95.3% | 98.1% | 97.7% |
| argument F1 | 0.876 | 0.884 | 0.920 | 0.917 |
| call F1 | 0.776 | 0.785 | 0.849 | 0.845 |
| schema compliant | 98.2% | 97.5% | 97.6% | 97.8% |
| 平均每条耗时（秒） | 1.69 | 1.47 | 2.87 | 2.88 |

**按调用个数分组（full-call accuracy）**

| 调用个数 | n | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| 1 | 474 | 74.7% | 75.9% | 83.8% | 82.5% |
| 2 | 424 | 65.1% | 67.4% | 77.8% | 77.4% |
| 3+ | 102 | 64.7% | 61.8% | 78.4% | 79.4% |

**按候选工具个数分组（full-call accuracy）**

| 候选工具数 | n | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| 1 | 275 | 73.8% | 74.6% | 84.7% | 84.0% |
| 2–3 | 417 | 65.9% | 69.3% | 76.7% | 76.5% |
| 4+ | 308 | 70.8% | 69.8% | 82.5% | 81.2% |

**错误类型（条数，每条错误只归入一类）**

| 错误类型 | A | B | C | D |
|---|---:|---:|---:|---:|
| 格式错误（invalid_format） | 42 | 39 | 3 | 5 |
| 调用个数不对（wrong_call_count） | 13 | 16 | 7 | 10 |
| 选错工具（wrong_tool） | 7 | 11 | 9 | 8 |
| 缺少参数（missing_argument） | 24 | 24 | 39 | 40 |
| 多加参数（extra_argument） | 73 | 71 | 28 | 26 |
| 参数值错误（wrong_value） | 145 | 130 | 107 | 111 |
| **合计** | **304** | **291** | **193** | **200** |

**配对检验（full-call accuracy）**

| 比较 | 差值 | 95% 置信区间 | 只有前者对 / 只有后者对 | McNemar p | Holm 校正后 p |
|---|---:|---|---:|---:|---:|
| A → C（0-shot 下 LoRA 的效果） | **+11.1** | [+8.7, +13.4] | 23 / 134 | < 0.001 | **< 0.001** |
| B → D（3-shot 下 LoRA 的效果） | **+9.1** | [+6.7, +11.4] | 30 / 121 | < 0.001 | **< 0.001** |
| A → B（原始模型加示例的效果） | +1.3 | [−0.7, +3.3] | 45 / 58 | 0.237 | 0.474 |
| C → D（LoRA 模型加示例的效果） | −0.7 | [−2.0, +0.6] | 26 / 19 | 0.371 | 0.474 |

### 2.2 Val 集（300 条，用于检查代码和选择 checkpoint）

| | A | B | C（ep1） | C（ep2，选中） | D |
|---|---:|---:|---:|---:|---:|
| full-call accuracy | 71.0% | 70.3% | 81.0% | 82.0% | 81.3% |

Val 和 test 的结论一致，说明选择 checkpoint 的过程没有对 val 过拟合。

### 2.3 分析

1. **LoRA 带来明显、显著的提升。** 0-shot 下提高 11.1 个百分点（69.6% → 80.7%），3-shot 下提高 9.1 个百分点。
   两个置信区间都完全在 0 以上，Holm 校正后仍然显著。错误数从约 300 条降到约 195 条，减少了三分之一。
2. **3 个示例基本没有作用。** 原始模型加示例只提高 1.3 个百分点，LoRA 模型加示例反而降低 0.7 个百分点，都不显著。
   而 prompt 长度从约 500 token 增加到约 1,240 token。对这个任务来说，示例不划算。
3. **LoRA 主要学会了“格式”和“数据集的习惯”：**
   - 格式错误从 42 降到 3，模型几乎总能输出合法 JSON。
   - 多加参数从 73 降到 28。原始模型常常把可选参数也填上默认值，而 xLAM 的标准答案通常不填。这种习惯很难用 prompt 说清楚，但能从训练数据里学到。
   - 参数值错误从 145 降到 107，但仍然是最大的错误来源。
4. **LoRA 也带来了一个副作用：** 缺少参数从 24 增加到 39。模型学会了少填参数，但有时省略得太多，把标准答案里需要的参数也省掉了。
5. **各类样本都有提升。** 1 个、2 个、3 个以上调用的样本都提高了约 9–14 个百分点。多调用（3+）的提升最大，从 64.7% 提高到 78.4%。
6. **代价很小。** 训练只需约 11 分钟和不到 20 GB 显存。推理变慢（2.9 秒对 1.7 秒），是因为 adapter 没有合并进模型权重。合并后速度可以和原始模型一样。

**局限：**
- 只测了一个模型（1.7B）和一个数据集。
- LoRA 只用了一组超参数，没有调参。
- xLAM 的标准答案本身有少量噪声：test 集中约 2.5% 的标准答案不符合它自己的工具定义（gold schema compliant = 97.5%），这部分样本模型很难“答对”。

---

## 3. 目录结构

```
llm-function-calling-benchmark/
├── fc/                        公共代码，所有脚本都调用它，保证 4 个配置用的逻辑完全一样
│   ├── paths.py               所有路径和模型名（Qwen/Qwen3-1.7B）
│   ├── io.py                  读写 jsonl、计算文件和内容的 sha256
│   ├── data.py                数据清洗、分层划分、挑选 3 个示例的规则
│   ├── prompts.py             唯一的 prompt 格式（推理和 LoRA 训练共用）、系统提示、标准答案文本
│   ├── parse.py               把模型输出解析成调用列表（严格 / 宽松两种）
│   ├── metrics.py             所有评价指标、单条打分、按组汇总
│   ├── errors.py              把每条错误归入一种错误类型
│   ├── stats.py               bootstrap 置信区间、配对 bootstrap、McNemar 精确检验、Holm 校正
│   └── report.py              A/B/C/D 四个配置与 4 个比较的定义，读取并核对四个运行（compare_all 和 make_figures 共用）
├── preprocess/
│   ├── prepare_data.py        第 1 步：校验原始文件、清洗、划分、挑示例、写 manifest，并检查结果可复现
│   └── token_stats.py         统计 prompt/答案的 token 长度，检查不会被截断
├── inference/
│   ├── run_inference.py       生成模型输出（A/B/C/D 共用；加 --adapter 就是 C/D），支持断点续跑
│   ├── dump_prompts.py        重建某个运行的 prompts.jsonl 并核对 token 数
│   └── demo_baseline.py       本地小规模演示（CPU/MPS），逐条打印输入、输出和标准答案
├── training/
│   ├── sft_data.py            把训练样本编码成 token，只对答案部分计 loss，按长度分组组 batch
│   ├── train_lora.py          LoRA 训练主程序，每个 epoch 保存一次 adapter
│   └── select_checkpoint.py   按预先定好的规则在 val 上选 checkpoint，写 selected.json
├── evaluation/
│   ├── score.py               给运行打分，生成 scores.jsonl 和 summary.json
│   ├── error_breakdown.py     错误分类，生成 errors.jsonl 和 errors_summary.json
│   └── show_results.py        在终端打印所有运行和训练的结果摘要
├── scripts/
│   ├── paired_compare.py      两个运行的配对检验（McNemar + bootstrap）
│   ├── compare_all.py         一次输出 4 个比较（McNemar + bootstrap + Holm）和全部报告表格 → outputs/comparisons/<split>/
│   └── make_figures.py        画报告和海报用的 5 张图 → outputs/figures/<split>/（PNG + PDF）
├── tests/                     单元测试（数据、解析、指标、错误分类、prompt、训练编码、统计检验），共 39 个
├── data/
│   ├── raw/                   原始 xlam_function_calling_60k.json（92 MB，不在仓库里，见第 4 节）
│   ├── splits/                当前使用的划分：train/val/test.jsonl、fewshot_demos.jsonl、manifest.json
│   └── splits_v1_single_call/ 旧版（只保留单调用样本）的划分，仅作存档
├── outputs/
│   ├── runs/<运行名>/          每次推理一个文件夹，见下表
│   ├── checkpoints/lora_r8/   正式 LoRA 训练：ep1/、ep2/（adapter 权重）、训练和 val loss 日志、
│   │                          显存记录、config.json、selected.json（选中 ep2）
│   ├── checkpoints/pilot_24gb_pilot/  显存试跑（检验 24 GB 是否够用），没有权重
│   ├── comparisons/<split>/   compare_all.py 的输出：paired_tests / main_metrics / by_group / paired_by_group / errors 的 CSV，
│   │                          report_tables.md（可直接贴进报告）和 compare_all.json（未四舍五入的全部数字）
│   ├── figures/<split>/       make_figures.py 的输出：fig1 主结果、fig2 错误类型、fig3 按调用个数、fig4 训练曲线、fig5 按候选工具数
│   ├── logs/                  每次推理和训练的终端日志
│   └── token_stats.json       token 长度统计
└── requirements.txt           依赖版本
```

**运行名的格式**：`{base|lora}_{val|test}_{0|3}shot[_epK]`。例如 `lora_test_0shot` 就是配置 C 在 test 上的结果。

每个 `outputs/runs/<运行名>/` 文件夹包含：

| 文件 | 内容 |
|---|---|
| `config.json` | 模型、adapter 路径和哈希、数据划分哈希、示例 id、解码设置、精度、GPU、软件版本、系统提示 |
| `prompts.jsonl` | 每条样本实际输入模型的完整 prompt |
| `predictions.jsonl` | 模型原始输出、token 数、每条耗时 |
| `scores.jsonl` | 每条样本的各项指标 |
| `summary.json` | 汇总指标、置信区间、分组结果 |
| `errors.jsonl` / `errors_summary.json` | 每条错误的类型、输出、标准答案，以及各类错误的计数 |

---

## 4. 如何运行

### 4.1 环境

```bash
git clone https://github.com/Polarislaris/llm-function-calling-benchmark.git
cd llm-function-calling-benchmark
pip install -r requirements.txt
```

- 我们在 Python 3.12、torch 2.14.1（CUDA 13.0）、transformers 5.19.0、peft 0.22.0 下运行。
- GPU 机器上要安装 torch 的 CUDA 版本。如果 `import transformers` 报 `torchvision::nms does not exist`，
  运行 `pip uninstall -y torchvision torchaudio` 即可，本项目用不到这两个包。
- 建议设置 `export HF_HOME=<一个持久化目录>`，模型权重（约 3.4 GB）只需下载一次。

### 4.2 只看结果（不需要 GPU）

所有推理输出和 adapter 都已经在仓库里，不用重新跑就可以查看和统计：

```bash
python tests/test_parse_metrics.py                 # 也可以用 python -m pytest tests -q 跑全部测试
python evaluation/show_results.py _test_           # 打印 4 个 test 运行的结果摘要
python scripts/paired_compare.py outputs/runs/base_test_0shot outputs/runs/lora_test_0shot
python scripts/compare_all.py                      # 4 个比较 + 全部表格 → outputs/comparisons/test/
python scripts/make_figures.py                     # 5 张图 → outputs/figures/test/（加 --split val 画 val）
```

### 4.3 完整复现

**第 1 步：数据（可选。仓库里已有划分好的数据，只有想重新生成时才需要原始文件）**

```bash
hf download lockon/xlam-function-calling-60k xlam_function_calling_60k.json \
    --repo-type dataset --local-dir data/raw      # 旧版 huggingface_hub 用 huggingface-cli download
python preprocess/prepare_data.py     # 会校验原始文件的内容哈希，结果与仓库里的划分完全一致
python preprocess/token_stats.py
```

**第 2 步：原始模型 A / B**（GPU，BF16，每个 test 运行约 30 分钟）

```bash
python inference/run_inference.py --split test --shots 0     # A
python inference/run_inference.py --split test --shots 3     # B
```

**第 3 步：LoRA 训练和选择 checkpoint**

```bash
python training/train_lora.py --pilot 20                     # 可选：用最长的样本试跑，检查显存
python training/train_lora.py --out outputs/checkpoints/lora_r8 --micro-batch 4 --grad-ckpt
python inference/run_inference.py --split val --shots 0 --adapter outputs/checkpoints/lora_r8/ep1 --checkpoint ep1
python inference/run_inference.py --split val --shots 0 --adapter outputs/checkpoints/lora_r8/ep2 --checkpoint ep2
python evaluation/score.py outputs/runs/lora_val_0shot_ep1 outputs/runs/lora_val_0shot_ep2
python training/select_checkpoint.py outputs/checkpoints/lora_r8
```

**第 4 步：LoRA 模型 C / D**（每个 test 运行约 45–50 分钟）

```bash
python inference/run_inference.py --split test --shots 0 --adapter outputs/checkpoints/lora_r8/ep2   # C
python inference/run_inference.py --split test --shots 3 --adapter outputs/checkpoints/lora_r8/ep2   # D
```

**第 5 步：打分和比较**

```bash
python evaluation/score.py outputs/runs/*_test_*
python evaluation/error_breakdown.py outputs/runs/*_test_*
python evaluation/show_results.py _test_
python scripts/paired_compare.py outputs/runs/base_test_0shot outputs/runs/lora_test_0shot
```

**说明：**
- 推理中断后，用同一条命令重跑即可，已完成的样本会被跳过。
- 如果设置（数据、adapter、GPU 等）和上次不一致，脚本会拒绝续跑，防止把不同条件下的结果混在一起。
- 正式结果要求 4 个配置使用同一种 GPU、BF16、batch size 1。

### 4.4 本地小演示（无 GPU 也可以）

```bash
python inference/demo_baseline.py --n 10            # 原始模型跑 10 条 val，逐条打印输入、输出和标准答案
python inference/demo_baseline.py --dry-run         # 不加载模型，只检查流程
```

本地用 CPU/MPS 和 FP32 运行，数字只用于自查，不能和正式结果比较。演示脚本不允许在 test 集上运行。

---

## 5. 分支说明

| 分支 | 内容 |
|---|---|
| `main` | **当前版本**：单轮、支持多调用（parallel calls），test 1,000 条，包含 A/B/C/D 在 val 和 test 上的全部结果和 LoRA adapter |
| `1204_yoyo_mutiCall` | 开发分支，当前内容与 `main` 相同。所有改动先在这里完成，再合并到 `main` |
| `main_v1_single_call` | 旧版 `main` 的备份：只保留单调用样本，test 400 条，只有原始模型 A/B 在 val 上的 CPU 结果。仅作存档，已不再使用 |

---

## 6. 复现性保证

- `data/splits/manifest.json` 记录了原始数据的内容哈希、每条清洗规则删掉的样本数和 id、各集合的统计，以及每个划分文件的 sha256。
- 每个运行的 `config.json` 记录了数据划分、示例、adapter 的哈希，以及 GPU 和软件版本。
- Test 集只在 checkpoint 选定、代码冻结之后运行一次。所有设计决定都只依据 val 集。

## 7. 后续工作

目标：从“做得规范”提升到“有发现”。按优先级排列，标注是否需要 GPU。

### P0：必须完成（无需 GPU）

- [x] **`compare_all.py`**：一次性输出 4 个比较的 McNemar 检验、bootstrap 置信区间和 Holm 校正，生成报告用的表格（CSV / Markdown）。
- [x] **更新 `make_figures.py`**：
  - 4 个配置的主指标柱状图（带 95% 置信区间）
  - 按调用个数、按候选工具数分组的对比图
  - 4 个配置的错误类型堆叠图
  - LoRA 训练 loss 曲线和每个 epoch 的 val loss
- [ ] **报告和海报**：重点放在“为什么”，不只是报告数字。

### P1：解释现象，冲 A 的关键（无需 GPU）

- [ ] **人工审核错误样本**：从 C 在 test 上的 193 条错误中随机抽 50 条，标注为以下四类之一：
  - 模型真错
  - 标准答案有误
  - 问题本身有歧义
  - 两种写法其实都对（例如 `"5"` 和 `5`）

  然后估算“去掉标签噪声后的真实准确率”，判断 LoRA 之后还剩多少提升空间。
- [ ] **LoRA 为什么少填参数**：缺少参数从 24 增加到 39。统计被省略的参数在工具定义里是必填还是可选，以及它在训练集里出现的频率，验证“学会省略可选参数，但学过头了”这个假设。
- [ ] **few-shot 为什么没用**：分析 A → B 的不一致样本（45 条只有 A 对，58 条只有 B 对），看示例帮到了哪些情况、又在哪些情况下起反作用（如多余的 `]`、输出多个数组、模仿示例而少填或多填参数）。
- [ ] **“参数值错误”细分**：这是最大的错误类别（LoRA 后仍有 107 条）。细分为类型错误（`"5"` 对 `5`）、格式错误（日期、单位、大小写）、数值错误、从问题中抽取了错误的内容等，看哪些是评分规则过严造成的，哪些是模型能力不足。

### P2：消融实验，提升研究深度（需要 GPU，每组约 15–60 分钟）

规则和主实验相同：每组都按事先定好的规则在 val 上选 checkpoint，选定后只在 test 上跑一次，不根据 test 结果调整任何设置。

- [ ] **训练数据量（最优先）**：用 250 / 500 / 1,000 / 3,000 条训练数据分别训练，画出“准确率–训练数据量”曲线，并把 A、B 的准确率作为水平参考线。

  要回答的问题：**需要多少条标注数据，LoRA 才能超过 few-shot？** 如果几百条就够，这是一个很实用的结论。

  训练子集从现有 train 集中按调用个数分层抽取，并用嵌套子集（小的子集包含在大的子集里）。

- [ ] **LoRA rank**：比较 r = 4 / 8 / 16 / 32（alpha = 2r），看模型容量是不是瓶颈。
- [ ] **学习率**：比较 1e-4 / 2e-4 / 4e-4，确认主结果不是某个学习率碰巧得到的。
- [ ] **合并 adapter 后的推理速度**：把 adapter 合并进模型权重后重新计时，证明 LoRA 不会增加推理成本（预计从约 2.9 秒/条降到约 1.7 秒/条）。同时核对合并前后的输出是否一致。

### P3：时间充裕再做

- [ ] **换一个模型规模**：在 Qwen3-0.6B 或 Qwen3-4B 上重复 A 和 C，看 LoRA 的提升是否随模型变大而缩小。
- [ ] **换一种示例选择方式**：按问题相似度为每条样本检索 3 个示例（检索式 few-shot），检验“示例没用”是因为示例固定，还是因为 few-shot 本身对这个任务没有帮助。
- [ ] **跨数据集泛化**：在另一个函数调用数据集（如 BFCL 的部分子集）上测试 A 和 C，看 LoRA 是学到了能力，还是只学到了 xLAM 的习惯。
