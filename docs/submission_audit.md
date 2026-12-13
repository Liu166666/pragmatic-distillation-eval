> Historical full-archive instructions/audit. This public-release candidate omits some PUB text and changes metadata; full-file checks require the unredacted local archive.

# Submission packaging audit — 2026-12-12

Basis: `Thesis_Zhenyi_Liu_EKCU_Revised(1).docx` and the supplied `config.zip`. The submitted code and data are a separate copy. Original inference scripts, scoring code, configuration, core predictions, sensitivity predictions and GSM8K results were retained. Exploratory and separate publication experiments, stale archives, smoke/failure logs, old qualitative master files, unrelated tests and their historical project-wide integrity manifests were excluded. The latter manifests refer to excluded files and cannot validate this reduced package. Individual prediction hashes and the historical checkpoint/reproduction metadata were preserved where relevant.

Changes: filtered T4 annotations (120/240), added final taxonomy names without changing human labels/notes, updated sampling/codebook/scope, revised regression extraction to verify the historical two-stage sample and write T4 records only, replaced obsolete candidate-wording instructions, added CPU verification script, README and package checksums. Historical random sampling consumes T12 draws solely to reproduce original sample membership.

Checks actually performed:
- Reconverted all 6,021 PUB examples and compared with saved processed records; validated 24,084 original predictions.
- Regenerated four primary summary CSVs and two 10,000-resample paired bootstrap CSVs; byte-identical to retained files.
- Compared saved V0 rerun files with originals: 14,252 predictions, 28,504 candidate scores, exact agreement. Checked 24 sensitivity prediction file hashes against their metadata.
- Recomputed 12 ordinary-accuracy comparisons and bootstrap intervals for T12/T13 V0–V2, and all 12 balanced-accuracy differences and gold-stratified bootstrap intervals. Numeric agreement with saved tables within 1e-10.
- Checked all 2,000 GSM8K responses against the original numerical extraction and normalization procedure. Correct counts: 375, 411, 51, 215.
- Recreated original historical two-stage T4 sample IDs, verified all 120 against retained annotations, checked 210 Qwen and 291 Llama regression cases, and verified final category totals 36 / 80 / 4. No manual annotation was changed or redone.
- 18 CPU unit tests passed.

Limitations: no large-model GPU inference or original environment installation was performed here. This is a saved-results and source-code audit, not a new independent model rerun. No separate plot-generation scripts for the thesis figures were identified in the retained current pipeline; underlying numerical tables are supplied. Institution-specific submission size, data-sharing rules and required packaging format were not provided. Original data-source licenses should be checked before wider redistribution. The package uses the title on the supplied revised thesis cover; it does not change the thesis or the university's registered title.
