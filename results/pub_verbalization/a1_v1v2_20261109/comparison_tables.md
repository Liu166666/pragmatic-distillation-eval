# A1 comparison tables

| Task | Family | Variant | Base accuracy (%) | Distilled accuracy (%) | Delta (pp) | 95% CI (pp) | S_v (pp) | 95% CI of S_v (pp) |
|---|---|---|---:|---:|---:|---|---:|---|
| task_12 | Qwen | V0 | 81.82 | 77.72 | -4.10 | [-5.50, -2.73] | +0.00 | [+0.00, +0.00] |
| task_12 | Qwen | V1 | 43.39 | 27.35 | -16.04 | [-18.10, -13.89] | -11.94 | [-14.44, -9.52] |
| task_12 | Qwen | V2 | 81.86 | 51.97 | -29.89 | [-32.34, -27.47] | -25.79 | [-28.17, -23.45] |
| task_12 | Llama | V0 | 84.08 | 68.86 | -15.22 | [-17.13, -13.27] | +0.00 | [+0.00, +0.00] |
| task_12 | Llama | V1 | 23.57 | 17.64 | -5.93 | [-7.22, -4.64] | +9.29 | [+6.98, +11.55] |
| task_12 | Llama | V2 | 82.09 | 55.17 | -26.92 | [-29.34, -24.50] | -11.71 | [-13.66, -9.75] |
| task_13 | Qwen | V0 | 64.50 | 64.50 | +0.00 | [-0.70, +0.70] | +0.00 | [+0.00, +0.00] |
| task_13 | Qwen | V1 | 65.90 | 64.10 | -1.80 | [-3.90, +0.30] | -1.80 | [-4.00, +0.30] |
| task_13 | Qwen | V2 | 73.30 | 53.60 | -19.70 | [-23.80, -15.50] | -19.70 | [-23.80, -15.50] |
| task_13 | Llama | V0 | 64.20 | 64.40 | +0.20 | [-0.20, +0.60] | +0.00 | [+0.00, +0.00] |
| task_13 | Llama | V1 | 55.00 | 64.00 | +9.00 | [+5.20, +12.80] | +8.80 | [+5.00, +12.60] |
| task_13 | Llama | V2 | 68.30 | 66.20 | -2.10 | [-6.20, +2.10] | -2.30 | [-6.40, +1.90] |

## Prediction flips and positive-label selection

Positive labels are index 0: Valid for T12 and Yes for T13. All rates below are percentages.

| Task | Model | Variant | Flip rate vs V0 (%) | Positive-label selection (%) |
|---|---|---|---:|---:|
| task_12 | qwen_math_7b | V0 | 0.00 | 95.04 |
| task_12 | qwen_math_7b | V1 | 62.08 | 35.00 |
| task_12 | qwen_math_7b | V2 | 4.17 | 95.01 |
| task_12 | distill_qwen_7b | V0 | 0.00 | 86.81 |
| task_12 | distill_qwen_7b | V1 | 73.78 | 14.20 |
| task_12 | distill_qwen_7b | V2 | 39.95 | 47.87 |
| task_12 | llama_8b | V0 | 0.00 | 99.80 |
| task_12 | llama_8b | V1 | 89.62 | 10.18 |
| task_12 | llama_8b | V2 | 5.19 | 94.62 |
| task_12 | distill_llama_8b | V0 | 0.00 | 72.10 |
| task_12 | distill_llama_8b | V1 | 70.58 | 2.07 |
| task_12 | distill_llama_8b | V2 | 24.39 | 50.53 |
| task_13 | qwen_math_7b | V0 | 0.00 | 98.60 |
| task_13 | qwen_math_7b | V1 | 11.40 | 88.40 |
| task_13 | qwen_math_7b | V2 | 34.60 | 64.60 |
| task_13 | distill_qwen_7b | V0 | 0.00 | 99.60 |
| task_13 | distill_qwen_7b | V1 | 0.60 | 99.80 |
| task_13 | distill_qwen_7b | V2 | 79.30 | 20.30 |
| task_13 | llama_8b | V0 | 0.00 | 99.70 |
| task_13 | llama_8b | V1 | 38.20 | 61.50 |
| task_13 | llama_8b | V2 | 4.10 | 96.00 |
| task_13 | distill_llama_8b | V0 | 0.00 | 99.90 |
| task_13 | distill_llama_8b | V1 | 0.80 | 99.10 |
| task_13 | distill_llama_8b | V2 | 48.20 | 51.70 |
