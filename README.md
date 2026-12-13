# Pragmatic Understanding in Reasoning-Distilled Large Language Models: A Comparative Study

MSc thesis research code and results — Zhenyi Liu (EKCU / JKU, 2026).
Repository: https://github.com/Liu166666/pragmatic-distillation-eval

## Scope and release notes

PUB T4, T12, T13, T14 (6,021 examples); four model checkpoints in `config.yaml`; original V0 predictions, candidate verbalization V0–V2 and balanced accuracy for T12/T13, paired bootstrap (10,000 resamples, seed 42), 120 manually reviewed T4 regressions, and independent GSM8K (first 500 test examples). No new model training or inference was performed for this release.

This is a public-release candidate, derived from the full local thesis archive. PUB original and processed source texts are withheld pending upstream redistribution clearance. T4/T14 predictions and regression/improvement records retain IDs and numerical fields but omit dataset text; the annotation CSV retains the 120 original labels, IDs and scores but omits context, candidate text and detailed notes. T12/T13 prediction files contain only fixed candidate verbalizations and numerical results and are retained byte-for-byte. GSM8K predictions and summary (Appendix C.6) are unchanged. Metadata omits tokenizer initialization kwargs that exposed personal paths. See `docs/public_release_changes.tsv`. The full local archive is preserved separately. Historical provenance hashes refer to the original files, not redacted public copies; `SHA256SUMS.txt` covers this release and `docs/original_SHA256SUMS.txt` is historical only.

## Data and environment

- PUB: Sravanthi et al. (2024), [paper](https://aclanthology.org/2024.findings-acl.719/), [dataset](https://huggingface.co/datasets/cfilt/PUB). Obtain the four original task JSONL files from the original dataset source, subject to applicable terms; place them as `data/raw/task_4.jsonl`, `task_12.jsonl`, `task_13.jsonl`, `task_14.jsonl`. Expected raw fields: id, pretext, options, correct answer. Verify counts and original file checksums against the historical manifest before claiming exact reproduction. Run `python scripts/convert_pub_tasks.py` to prepare them. The original source files are not automatically downloaded by this repository.
- GSM8K: Cobbe et al. (2021), [source](https://github.com/openai/grade-school-math), MIT (see `licenses/GSM8K-MIT.txt`). The exact retained test set and 500-example subset are included.
- Historical GPU environment: Windows, Python 3.12.4, RTX 4060, PyTorch 2.5.1+cu121, Transformers 4.46.3, BitsAndBytes 0.49.2, Accelerate 1.13.0. See `requirements.txt` and `requirements_final.txt` for recorded dependencies. Install CUDA-compatible PyTorch from its official wheel index, then other dependencies in a fresh virtual environment. Llama may require accepting its model terms and authenticating with Hugging Face. No model weights or credentials are included. Historical original-run model revisions were not recorded; later V0/V1/V2 metadata records cached revisions.

## CPU verification (public files)

From the repository root, install NumPy and run:

```sh
python -m pip install numpy
python scripts/summarize_results.py --results_dir recomputed
python scripts/bootstrap_significance.py --output_dir recomputed/significance
python scripts/verify_public_records.py
```

The first two are original retained analysis scripts; the third is a release-time check of numerical records, not an original experiment. Compare recomputed CSVs with `results/`. The full historical audit `scripts/verify_saved_results.py`, full regression extraction, and data-dependent tests require the original unredacted files (including full predictions and annotations); they are preserved for use with the full local archive, not expected to pass on this public subset. See `docs/submission_audit.md` for the earlier full-archive checks. No new GPU runs were conducted for this packaging.

## Rerun inference (GPU)

After obtaining the exact PUB data, run in a separate working copy. Example commands (repeat for model/task keys in `config.yaml`):

```sh
python scripts/run_eval.py --model qwen_math_7b --task task_4 --output_dir recomputed/raw_predictions
python scripts/run_gsm8k_eval.py --model qwen_math_7b --max_new_tokens 256 --output_dir recomputed/gsm8k/predictions
```

GSM8K also writes its summary to `results/gsm8k/`; use a separate copy. For V0–V2, see `docs/pub_verbalization_A1.md` (requires original full V0 data and cached model weights). Original inference algorithms and scripts are retained, not rewritten. Manual annotation is not automatically reproducible by code.

## Thesis-to-code mapping

| Thesis section | Implementation | Saved output |
|---|---|---|
| 3.2, Appendix A | `scripts/convert_pub_tasks.py`, `src/task_converter.py` | `data/processed/task_*_converted.jsonl` (local only) |
| 3.3, 4.1–4.2 | `scripts/run_eval.py`, `src/scoring.py`, `src/evaluator.py` | `results/raw_predictions/`, `results/core_*.csv` |
| 3.4, 4.5, Appendix C.6 | `scripts/run_gsm8k_eval.py` | `results/gsm8k/predictions/`, `results/gsm8k/gsm8k_scores_zero_shot_final.csv` |
| 3.5, 4.3 | `scripts/bootstrap_significance.py` | `results/significance/` |
| 3.3.4, 4.6 | `src/pub_verbalization.py`, `scripts/run_pub_verbalization.py`, `results/pub_verbalization/a1_balanced_statistics/balanced_stats.py` | `results/pub_verbalization/` |
| 3.6, 4.4, Appendix B | `scripts/extract_regression_cases.py` | `results/error_analysis/manual_error_annotation_120_T4.csv`, `taxonomy_counts_120.csv`, `error_analysis_codebook.md` (same directory) |
| 3.7.3, 4.7 | `scripts/run_pub_verbalization.py`, `scripts/verify_saved_results.py` | `results/pub_verbalization/v0_llama_resume_20261109_1847/complete_v0_verification_summary.csv` |

## Licensing

The GSM8K license applies to GSM8K material, not to the entire repository. PUB and model materials remain subject to their respective upstream terms. No blanket open-source license is granted here for the author's code; the author must confirm any future license choice. Public release does not itself grant unrestricted reuse. Review the release before changing the repository visibility.
