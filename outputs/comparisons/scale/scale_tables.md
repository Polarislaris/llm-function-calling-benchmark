# Data-scale ablation (test, n = 1,000, 0-shot)

## Main
| system | n_train | full_call_acc | ci_lo | ci_hi | json_valid | count_correct | tool_correct | arg_f1 | call_f1 | n_errors | gpu | selected_epoch | val_full_call_acc | train_minutes | train_steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base, 0-shot | 0 | 69.6 | 66.8 | 72.4 | 95.8 | 97.3 | 96.6 | 87.6 | 77.6 | 304 | NVIDIA A100-SXM4-80GB |  |  |  |  |
| Base, 3-shot | 0 | 70.9 | 68.1 | 73.7 | 96.1 | 96.4 | 95.3 | 88.4 | 78.5 | 291 | NVIDIA A100-SXM4-80GB |  |  |  |  |
| LoRA, n=500 | 500 | 75.1 | 72.4 | 77.7 | 98.6 | 96.3 | 95.5 | 90.1 | 80.4 | 249 | NVIDIA A100-PCIE-40GB | ep1 | 78.7 | 2.6 | 64 |
| LoRA, n=1,000 | 1000 | 79.1 | 76.6 | 81.5 | 99.2 | 97.9 | 97.1 | 91.7 | 83.6 | 209 | NVIDIA A100-PCIE-40GB | ep2 | 80.3 | 4.7 | 126 |
| LoRA, n=3,000 | 3000 | 80.7 | 78.3 | 83.1 | 99.7 | 99.0 | 98.1 | 92.0 | 84.9 | 193 | NVIDIA A100-SXM4-80GB | ep2 | 82.0 | 10.6 | 376 |
| LoRA, n=6,000 | 6000 | 81.9 | 79.5 | 84.2 | 99.8 | 99.3 | 98.6 | 92.5 | 85.8 | 181 | NVIDIA A100-SXM4-80GB | ep2 | 83.0 | 21.1 | 750 |
| LoRA, n=12,000 | 12000 | 84.3 | 82.0 | 86.5 | 99.8 | 99.4 | 98.9 | 93.6 | 87.6 | 157 | NVIDIA A100-SXM4-80GB | ep2 | 87.0 | 41.9 | 1500 |

## Paired tests (Holm within each family)
| family | from | to | diff_pt | ci_lo | ci_hi | fixed | broken | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| adjacent sizes | LoRA, n=500 | LoRA, n=1,000 | 4.0 | 2.4 | 5.7 | 54 | 14 | 1.1e-06 | 4.4e-06 |
| adjacent sizes | LoRA, n=1,000 | LoRA, n=3,000 | 1.6 | 0.1 | 3.1 | 36 | 20 | 0.044046546102150766 | 0.08809309220430153 |
| adjacent sizes | LoRA, n=3,000 | LoRA, n=6,000 | 1.2 | -0.1 | 2.6 | 30 | 18 | 0.11140289106101878 | 0.11140289106101878 |
| adjacent sizes | LoRA, n=6,000 | LoRA, n=12,000 | 2.4 | 1.0 | 3.8 | 37 | 13 | 0.00094 | 0.002808668732555475 |
| vs base 0-shot (A) | Base, 0-shot | LoRA, n=500 | 5.5 | 3.3 | 7.6 | 90 | 35 | 9.2e-07 | 9.2e-07 |
| vs base 0-shot (A) | Base, 0-shot | LoRA, n=1,000 | 9.5 | 7.2 | 11.8 | 119 | 24 | 2.5e-16 | 5e-16 |
| vs base 0-shot (A) | Base, 0-shot | LoRA, n=3,000 | 11.1 | 8.8 | 13.5 | 134 | 23 | 3e-20 | 9e-20 |
| vs base 0-shot (A) | Base, 0-shot | LoRA, n=6,000 | 12.3 | 9.9 | 14.8 | 148 | 25 | 1.9e-22 | 7.5e-22 |
| vs base 0-shot (A) | Base, 0-shot | LoRA, n=12,000 | 14.7 | 12.2 | 17.3 | 168 | 21 | 1.1e-29 | 5.7e-29 |
| vs base 3-shot (B) | Base, 3-shot | LoRA, n=500 | 4.2 | 1.9 | 6.5 | 92 | 50 | 0.00053 | 0.00053 |
| vs base 3-shot (B) | Base, 3-shot | LoRA, n=1,000 | 8.2 | 5.9 | 10.5 | 114 | 32 | 5.4e-12 | 1.1e-11 |
| vs base 3-shot (B) | Base, 3-shot | LoRA, n=3,000 | 9.8 | 7.4 | 12.2 | 130 | 32 | 3.3e-15 | 9.8e-15 |
| vs base 3-shot (B) | Base, 3-shot | LoRA, n=6,000 | 11.0 | 8.6 | 13.4 | 136 | 26 | 3.5e-19 | 1.4e-18 |
| vs base 3-shot (B) | Base, 3-shot | LoRA, n=12,000 | 13.4 | 10.9 | 15.9 | 158 | 24 | 2.2e-25 | 1.1e-24 |

## Log-linear fit
Accuracy = 60.02 + 1.79 x log2(n) points; 95% CI of the slope [1.32, 2.26]; largest residual 1.29 pt.

| from | to | gain_pt | doublings | gain_per_doubling_pt | gain_per_1000_added_pt |
|---|---|---|---|---|---|
| 500 | 1000 | 4.0 | 1.0 | 4.0 | 8.0 |
| 1000 | 3000 | 1.6 | 1.58 | 1.01 | 0.8 |
| 3000 | 6000 | 1.2 | 1.0 | 1.2 | 0.4 |
| 6000 | 12000 | 2.4 | 1.0 | 2.4 | 0.4 |

## By group
| breakdown | group | n | system | full_call_acc | ci_lo | ci_hi | tool_correct | count_correct |
|---|---|---|---|---|---|---|---|---|
| by_n_calls | 1 | 474 | Base, 0-shot | 74.7 | 70.7 | 78.5 | 98.9 | 99.4 |
| by_n_calls | 1 | 474 | Base, 3-shot | 75.9 | 71.9 | 79.8 | 96.4 | 97.5 |
| by_n_calls | 1 | 474 | LoRA, n=500 | 80.2 | 76.6 | 83.8 | 98.3 | 98.9 |
| by_n_calls | 1 | 474 | LoRA, n=1,000 | 82.1 | 78.5 | 85.4 | 98.1 | 98.7 |
| by_n_calls | 1 | 474 | LoRA, n=3,000 | 83.8 | 80.4 | 86.9 | 98.3 | 98.7 |
| by_n_calls | 1 | 474 | LoRA, n=6,000 | 84.0 | 80.6 | 87.1 | 98.9 | 99.2 |
| by_n_calls | 1 | 474 | LoRA, n=12,000 | 86.1 | 82.9 | 89.2 | 99.4 | 99.6 |
| by_n_calls | 2 | 424 | Base, 0-shot | 65.1 | 60.6 | 69.6 | 96.5 | 97.4 |
| by_n_calls | 2 | 424 | Base, 3-shot | 67.5 | 63.0 | 71.9 | 96.5 | 97.6 |
| by_n_calls | 2 | 424 | LoRA, n=500 | 71.9 | 67.7 | 76.2 | 94.6 | 95.5 |
| by_n_calls | 2 | 424 | LoRA, n=1,000 | 76.4 | 72.4 | 80.4 | 96.7 | 97.6 |
| by_n_calls | 2 | 424 | LoRA, n=3,000 | 77.8 | 73.8 | 81.8 | 98.1 | 99.5 |
| by_n_calls | 2 | 424 | LoRA, n=6,000 | 80.4 | 76.6 | 84.2 | 98.3 | 99.5 |
| by_n_calls | 2 | 424 | LoRA, n=12,000 | 83.0 | 79.5 | 86.6 | 98.6 | 99.3 |
| by_n_calls | 3+ | 102 | Base, 0-shot | 64.7 | 54.9 | 73.5 | 86.3 | 87.3 |
| by_n_calls | 3+ | 102 | Base, 3-shot | 61.8 | 52.0 | 70.6 | 85.3 | 86.3 |
| by_n_calls | 3+ | 102 | LoRA, n=500 | 64.7 | 55.9 | 73.5 | 86.3 | 87.3 |
| by_n_calls | 3+ | 102 | LoRA, n=1,000 | 76.5 | 67.7 | 84.3 | 94.1 | 95.1 |
| by_n_calls | 3+ | 102 | LoRA, n=3,000 | 78.4 | 70.6 | 86.3 | 97.1 | 98.0 |
| by_n_calls | 3+ | 102 | LoRA, n=6,000 | 78.4 | 70.6 | 86.3 | 98.0 | 99.0 |
| by_n_calls | 3+ | 102 | LoRA, n=12,000 | 81.4 | 73.5 | 88.2 | 98.0 | 99.0 |
| by_n_tools | 1 | 275 | Base, 0-shot | 73.8 | 68.4 | 78.9 | 96.7 | 96.7 |
| by_n_tools | 1 | 275 | Base, 3-shot | 74.5 | 69.1 | 79.6 | 97.1 | 97.1 |
| by_n_tools | 1 | 275 | LoRA, n=500 | 78.5 | 73.5 | 83.3 | 94.9 | 94.9 |
| by_n_tools | 1 | 275 | LoRA, n=1,000 | 81.1 | 76.4 | 85.5 | 97.5 | 97.5 |
| by_n_tools | 1 | 275 | LoRA, n=3,000 | 84.7 | 80.4 | 88.7 | 98.9 | 98.9 |
| by_n_tools | 1 | 275 | LoRA, n=6,000 | 85.1 | 80.7 | 89.1 | 99.3 | 99.3 |
| by_n_tools | 1 | 275 | LoRA, n=12,000 | 86.9 | 82.9 | 90.9 | 99.3 | 99.3 |
| by_n_tools | 2-3 | 417 | Base, 0-shot | 65.9 | 61.4 | 70.5 | 95.7 | 96.6 |
| by_n_tools | 2-3 | 417 | Base, 3-shot | 69.3 | 65.0 | 73.6 | 95.2 | 96.6 |
| by_n_tools | 2-3 | 417 | LoRA, n=500 | 71.9 | 67.6 | 76.3 | 95.7 | 96.6 |
| by_n_tools | 2-3 | 417 | LoRA, n=1,000 | 76.5 | 72.4 | 80.6 | 96.6 | 97.8 |
| by_n_tools | 2-3 | 417 | LoRA, n=3,000 | 76.7 | 72.7 | 80.8 | 97.6 | 99.0 |
| by_n_tools | 2-3 | 417 | LoRA, n=6,000 | 78.7 | 74.6 | 82.5 | 98.1 | 99.3 |
| by_n_tools | 2-3 | 417 | LoRA, n=12,000 | 81.3 | 77.5 | 84.9 | 98.6 | 99.5 |
| by_n_tools | 4+ | 308 | Base, 0-shot | 70.8 | 65.6 | 75.6 | 97.7 | 98.7 |
| by_n_tools | 4+ | 308 | Base, 3-shot | 69.8 | 64.6 | 74.7 | 93.8 | 95.5 |
| by_n_tools | 4+ | 308 | LoRA, n=500 | 76.3 | 71.4 | 80.8 | 95.8 | 97.1 |
| by_n_tools | 4+ | 308 | LoRA, n=1,000 | 80.8 | 76.3 | 85.1 | 97.4 | 98.4 |
| by_n_tools | 4+ | 308 | LoRA, n=3,000 | 82.5 | 77.9 | 86.7 | 98.1 | 99.0 |
| by_n_tools | 4+ | 308 | LoRA, n=6,000 | 83.4 | 78.9 | 87.3 | 98.7 | 99.4 |
| by_n_tools | 4+ | 308 | LoRA, n=12,000 | 86.0 | 82.1 | 89.6 | 99.0 | 99.4 |
| by_n_args | 0-1 | 233 | Base, 0-shot | 82.4 | 77.2 | 87.1 | 97.9 | 98.7 |
| by_n_args | 0-1 | 233 | Base, 3-shot | 84.1 | 79.4 | 88.8 | 97.4 | 98.7 |
| by_n_args | 0-1 | 233 | LoRA, n=500 | 90.1 | 86.3 | 94.0 | 98.3 | 98.7 |
| by_n_args | 0-1 | 233 | LoRA, n=1,000 | 92.3 | 88.8 | 95.3 | 98.3 | 98.7 |
| by_n_args | 0-1 | 233 | LoRA, n=3,000 | 94.0 | 91.0 | 97.0 | 98.7 | 98.7 |
| by_n_args | 0-1 | 233 | LoRA, n=6,000 | 94.0 | 91.0 | 97.0 | 99.1 | 99.1 |
| by_n_args | 0-1 | 233 | LoRA, n=12,000 | 94.4 | 91.4 | 97.0 | 99.1 | 99.1 |
| by_n_args | 2-3 | 527 | Base, 0-shot | 72.5 | 68.5 | 76.3 | 98.1 | 98.5 |
| by_n_args | 2-3 | 527 | Base, 3-shot | 74.2 | 70.4 | 77.8 | 96.0 | 96.8 |
| by_n_args | 2-3 | 527 | LoRA, n=500 | 77.2 | 73.6 | 80.8 | 96.4 | 97.0 |
| by_n_args | 2-3 | 527 | LoRA, n=1,000 | 81.2 | 77.8 | 84.4 | 97.7 | 98.7 |
| by_n_args | 2-3 | 527 | LoRA, n=3,000 | 81.8 | 78.4 | 85.0 | 98.5 | 99.4 |
| by_n_args | 2-3 | 527 | LoRA, n=6,000 | 83.3 | 80.1 | 86.5 | 99.2 | 100.0 |
| by_n_args | 2-3 | 527 | LoRA, n=12,000 | 86.0 | 82.9 | 88.8 | 99.2 | 99.6 |
| by_n_args | 4+ | 240 | Base, 0-shot | 50.8 | 44.6 | 57.1 | 92.1 | 93.3 |
| by_n_args | 4+ | 240 | Base, 3-shot | 50.8 | 44.6 | 57.1 | 91.7 | 93.3 |
| by_n_args | 4+ | 240 | LoRA, n=500 | 55.8 | 49.6 | 62.1 | 90.8 | 92.5 |
| by_n_args | 4+ | 240 | LoRA, n=1,000 | 61.7 | 55.4 | 67.9 | 94.6 | 95.4 |
| by_n_args | 4+ | 240 | LoRA, n=3,000 | 65.4 | 59.2 | 71.2 | 96.7 | 98.3 |
| by_n_args | 4+ | 240 | LoRA, n=6,000 | 67.1 | 61.3 | 72.9 | 96.7 | 97.9 |
| by_n_args | 4+ | 240 | LoRA, n=12,000 | 70.8 | 64.6 | 76.7 | 97.9 | 99.2 |

## Gain over the base model by group
| breakdown | group | n | system | gain_vs_base_pt | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| by_n_calls | 1 | 474 | LoRA, n=500 | 5.5 | 2.5 | 8.4 |
| by_n_calls | 2 | 424 | LoRA, n=500 | 6.8 | 3.1 | 10.4 |
| by_n_calls | 3+ | 102 | LoRA, n=500 | 0.0 | -5.9 | 4.9 |
| by_n_calls | 3+ minus 1 |  | LoRA, n=500 | -5.5 | -11.7 | 0.6 |
| by_n_calls | 1 | 474 | LoRA, n=1,000 | 7.4 | 4.2 | 10.5 |
| by_n_calls | 2 | 424 | LoRA, n=1,000 | 11.3 | 7.8 | 14.9 |
| by_n_calls | 3+ | 102 | LoRA, n=1,000 | 11.8 | 4.9 | 18.7 |
| by_n_calls | 3+ minus 1 |  | LoRA, n=1,000 | 4.4 | -3.3 | 12.4 |
| by_n_calls | 1 | 474 | LoRA, n=3,000 | 9.1 | 5.9 | 12.2 |
| by_n_calls | 2 | 424 | LoRA, n=3,000 | 12.7 | 9.2 | 16.5 |
| by_n_calls | 3+ | 102 | LoRA, n=3,000 | 13.7 | 4.9 | 22.5 |
| by_n_calls | 3+ minus 1 |  | LoRA, n=3,000 | 4.7 | -4.5 | 14.1 |
| by_n_calls | 1 | 474 | LoRA, n=6,000 | 9.3 | 5.9 | 12.7 |
| by_n_calls | 2 | 424 | LoRA, n=6,000 | 15.3 | 11.6 | 19.3 |
| by_n_calls | 3+ | 102 | LoRA, n=6,000 | 13.7 | 4.9 | 22.5 |
| by_n_calls | 3+ minus 1 |  | LoRA, n=6,000 | 4.4 | -4.7 | 13.8 |
| by_n_calls | 1 | 474 | LoRA, n=12,000 | 11.4 | 8.0 | 14.8 |
| by_n_calls | 2 | 424 | LoRA, n=12,000 | 17.9 | 13.7 | 22.2 |
| by_n_calls | 3+ | 102 | LoRA, n=12,000 | 16.7 | 7.8 | 25.5 |
| by_n_calls | 3+ minus 1 |  | LoRA, n=12,000 | 5.3 | -3.7 | 14.6 |
| by_n_tools | 1 | 275 | LoRA, n=500 | 4.7 | 1.1 | 8.7 |
| by_n_tools | 2-3 | 417 | LoRA, n=500 | 6.0 | 2.4 | 9.8 |
| by_n_tools | 4+ | 308 | LoRA, n=500 | 5.5 | 1.9 | 9.4 |
| by_n_tools | 4+ minus 1 |  | LoRA, n=500 | 0.8 | -4.5 | 6.2 |
| by_n_tools | 1 | 275 | LoRA, n=1,000 | 7.3 | 3.6 | 11.3 |
| by_n_tools | 2-3 | 417 | LoRA, n=1,000 | 10.6 | 6.7 | 14.4 |
| by_n_tools | 4+ | 308 | LoRA, n=1,000 | 10.1 | 6.2 | 14.3 |
| by_n_tools | 4+ minus 1 |  | LoRA, n=1,000 | 2.8 | -2.7 | 8.3 |
| by_n_tools | 1 | 275 | LoRA, n=3,000 | 10.9 | 6.9 | 14.9 |
| by_n_tools | 2-3 | 417 | LoRA, n=3,000 | 10.8 | 7.0 | 14.6 |
| by_n_tools | 4+ | 308 | LoRA, n=3,000 | 11.7 | 7.5 | 16.2 |
| by_n_tools | 4+ minus 1 |  | LoRA, n=3,000 | 0.8 | -5.1 | 6.5 |
| by_n_tools | 1 | 275 | LoRA, n=6,000 | 11.3 | 7.3 | 15.6 |
| by_n_tools | 2-3 | 417 | LoRA, n=6,000 | 12.7 | 8.6 | 16.8 |
| by_n_tools | 4+ | 308 | LoRA, n=6,000 | 12.7 | 8.4 | 17.2 |
| by_n_tools | 4+ minus 1 |  | LoRA, n=6,000 | 1.4 | -4.9 | 7.5 |
| by_n_tools | 1 | 275 | LoRA, n=12,000 | 13.1 | 8.7 | 17.5 |
| by_n_tools | 2-3 | 417 | LoRA, n=12,000 | 15.3 | 11.3 | 19.7 |
| by_n_tools | 4+ | 308 | LoRA, n=12,000 | 15.3 | 11.0 | 19.8 |
| by_n_tools | 4+ minus 1 |  | LoRA, n=12,000 | 2.2 | -4.1 | 8.7 |
| by_n_args | 0-1 | 233 | LoRA, n=500 | 7.7 | 3.9 | 11.6 |
| by_n_args | 2-3 | 527 | LoRA, n=500 | 4.7 | 1.7 | 8.0 |
| by_n_args | 4+ | 240 | LoRA, n=500 | 5.0 | 0.4 | 9.6 |
| by_n_args | 4+ minus 0-1 |  | LoRA, n=500 | -2.7 | -8.7 | 3.2 |
| by_n_args | 0-1 | 233 | LoRA, n=1,000 | 9.9 | 5.6 | 14.2 |
| by_n_args | 2-3 | 527 | LoRA, n=1,000 | 8.7 | 5.7 | 12.0 |
| by_n_args | 4+ | 240 | LoRA, n=1,000 | 10.8 | 5.8 | 16.2 |
| by_n_args | 4+ minus 0-1 |  | LoRA, n=1,000 | 1.0 | -5.8 | 7.7 |
| by_n_args | 0-1 | 233 | LoRA, n=3,000 | 11.6 | 7.3 | 15.9 |
| by_n_args | 2-3 | 527 | LoRA, n=3,000 | 9.3 | 6.3 | 12.3 |
| by_n_args | 4+ | 240 | LoRA, n=3,000 | 14.6 | 8.8 | 20.4 |
| by_n_args | 4+ minus 0-1 |  | LoRA, n=3,000 | 3.0 | -4.2 | 10.1 |
| by_n_args | 0-1 | 233 | LoRA, n=6,000 | 11.6 | 7.3 | 15.9 |
| by_n_args | 2-3 | 527 | LoRA, n=6,000 | 10.8 | 7.6 | 14.0 |
| by_n_args | 4+ | 240 | LoRA, n=6,000 | 16.2 | 10.0 | 22.5 |
| by_n_args | 4+ minus 0-1 |  | LoRA, n=6,000 | 4.7 | -2.9 | 12.2 |
| by_n_args | 0-1 | 233 | LoRA, n=12,000 | 12.0 | 7.7 | 16.3 |
| by_n_args | 2-3 | 527 | LoRA, n=12,000 | 13.5 | 10.1 | 16.9 |
| by_n_args | 4+ | 240 | LoRA, n=12,000 | 20.0 | 13.8 | 26.2 |
| by_n_args | 4+ minus 0-1 |  | LoRA, n=12,000 | 8.0 | 0.4 | 15.6 |

## Error categories
| system | n_errors | invalid_format | wrong_call_count | wrong_tool | missing_argument | extra_argument | wrong_value |
|---|---|---|---|---|---|---|---|
| Base, 0-shot | 304 | 42 | 13 | 7 | 24 | 73 | 145 |
| Base, 3-shot | 291 | 39 | 16 | 11 | 24 | 71 | 130 |
| LoRA, n=500 | 249 | 14 | 23 | 8 | 31 | 44 | 129 |
| LoRA, n=1,000 | 209 | 8 | 13 | 8 | 36 | 30 | 114 |
| LoRA, n=3,000 | 193 | 3 | 7 | 9 | 39 | 28 | 107 |
| LoRA, n=6,000 | 181 | 2 | 5 | 7 | 34 | 26 | 107 |
| LoRA, n=12,000 | 157 | 2 | 4 | 5 | 25 | 25 | 96 |

## Per-example changes
| from | to | fixed | broken | still_wrong | still_right |
|---|---|---|---|---|---|
| Base, 0-shot | LoRA, n=500 | 90 | 35 | 214 | 661 |
| LoRA, n=500 | LoRA, n=1,000 | 54 | 14 | 195 | 737 |
| LoRA, n=1,000 | LoRA, n=3,000 | 36 | 20 | 173 | 771 |
| LoRA, n=3,000 | LoRA, n=6,000 | 30 | 18 | 163 | 789 |
| LoRA, n=6,000 | LoRA, n=12,000 | 37 | 13 | 144 | 806 |

Wrong for the base model and at every LoRA size: 113; right everywhere: 637.
