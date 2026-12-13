> Historical full-archive instructions/audit. This public-release candidate omits some PUB text and changes metadata; full-file checks require the unredacted local archive.

# PUB candidate wording sensitivity and V0 reproducibility

This submission retains the completed evaluation of T12 and T13 for all four models and all three verbalizations. Original context, official labels and candidate order are unchanged; only the candidate strings and dependent answer_text change. See `src/pub_verbalization.py` for the precise strings and `results/pub_verbalization/a1_v1v2_20261109/experiment_config.json` for the historical checkpoint revisions.

The original evaluation scores candidates via the mean conditional token log probability, with separate context and candidate tokenization and no automatically added special tokens. The full V0 rerun exactly matched the original 14,252 predictions and 28,504 candidate scores in the retained records. Historical original-run checkpoint revisions were not recorded. The V0 rerun and V1/V2 metadata record the revisions and software used in those later runs.

## GPU rerun (fresh run ID; cached model weights required)

Run from the project root using the original dependency environment. `dry-run` records protected file hashes and cached revisions. Example for all models, PowerShell:

```powershell
$run = 'new_verbalization_run'
$models = @('qwen_math_7b','distill_qwen_7b','llama_8b','distill_llama_8b')
python scripts/run_pub_verbalization.py dry-run --run-id $run
foreach ($m in $models) {
  foreach ($t in @('task_12','task_13')) {
    foreach ($v in @('V0','V1','V2')) {
      python scripts/run_pub_verbalization.py evaluate --run-id $run --model $m --task $t --variant $v
      if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed; inspect output before continuing' }
    }
  }
}
python scripts/run_pub_verbalization.py verify --run-id $run
python scripts/run_pub_verbalization.py analyze --run-id $run
python scripts/run_pub_verbalization.py check-protection --run-id $run
```

The runner is intentionally offline during model loading and checks cached revisions; prepare model caches first. It requires a full V0 prediction regression before V1/V2. Do not treat successful CPU checks as GPU validation. The retained original results are protected by running new experiments in a separate working copy. For CPU reanalysis of submitted predictions, see the root README and `scripts/verify_saved_results.py`.
