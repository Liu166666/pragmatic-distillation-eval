"""A1 command entrypoint. No model imports on dry-run/audit/analysis paths."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import read_jsonl
from src.pub_verbalization import (ROOT, OUTPUT, COUNTS, MODELS, VARIANTS, analyze,
    compare_v0, dump, load_samples, overlay, reserve_run, sha, validate_predictions, write_csv)


def protected():
    # Include every pre-existing benchmark/result outside the isolated A1 tree.
    files = [p for directory in ('data', 'results') for p in (ROOT/directory).rglob('*')
             if p.is_file() and OUTPUT not in p.parents]
    files += [ROOT/p for p in ('config.yaml', 'src/scoring.py', 'src/evaluator.py',
        'src/model_loader.py', 'scripts/bootstrap_significance.py')]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def audit():
    report = {}
    from src.task_converter import CONVERTERS
    for task in COUNTS:
        samples = load_samples(task)
        if CONVERTERS[task](read_jsonl(ROOT/f'data/raw/{task}.jsonl')) != samples:
            raise ValueError('Raw conversion regression')
        originals = {}
        for model in MODELS:
            rows = read_jsonl(ROOT/f'results/raw_predictions/{model}_{task}.jsonl')
            validate_predictions(rows, samples, task, 'V0')
            originals[model] = {'n': len(rows), 'accuracy': sum(r['correct'] for r in rows)/len(rows)}
        report[task] = {'n': len(samples), 'v0_exact_match': True, 'original_predictions': originals}
    return report


def cache_revisions():
    import yaml
    from huggingface_hub.constants import HF_HUB_CACHE
    config = yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))
    revisions = {}
    for key in MODELS:
        name = config['models'][key]['name']
        ref = Path(HF_HUB_CACHE)/('models--'+name.replace('/', '--'))/'refs/main'
        revisions[key] = ref.read_text().strip() if ref.exists() else None
    return revisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['dry-run', 'evaluate', 'analyze', 'verify', 'check-protection'])
    p.add_argument('--run-id', required=True)
    p.add_argument('--task', choices=list(COUNTS))
    p.add_argument('--model', choices=MODELS)
    p.add_argument('--variant', choices=['V0','V1','V2'])
    p.add_argument('--max-samples', type=int)
    a = p.parse_args()
    if a.action == 'dry-run':
        report = audit()
        run = reserve_run(a.run_id)
        dump(run/'protection.json', protected())
        dump(run/'audit.json', report)
        dump(run/'cache_revisions.json', cache_revisions())
        print(json.dumps(report, indent=2))
        print('No model loaded. Historical prediction reproduction remains unverified.')
        return
    if Path(a.run_id).name != a.run_id or a.run_id in ('.','..') or '/' in a.run_id or '\\' in a.run_id:
        p.error('Invalid run-id')
    run = OUTPUT/a.run_id
    manifest = json.loads((run/'protection.json').read_text(encoding='utf-8'))
    def check_protection():
        changed = [name for name, digest in manifest.items() if sha(ROOT/name) != digest]
        if changed:
            raise ValueError(f'Protected files changed: {changed}')
    check_protection()
    if a.action == 'check-protection':
        print(f'All {len(manifest)} protected files unchanged.')
        return
    if a.action == 'evaluate':
        if not all((a.task, a.model, a.variant)) or (a.max_samples is not None and a.max_samples <= 0):
            p.error('evaluate needs --task --model --variant; max-samples must be positive')
        samples = load_samples(a.task)
        if a.max_samples:
            samples = samples[:a.max_samples]
        stem = f'{a.model}_{a.task}_{a.variant}'
        # Atomic reservation; failed attempts retain their lock and require a new run ID.
        with (run/f'{stem}.lock').open('x') as f:
            f.write(datetime.now(timezone.utc).isoformat())
        if (run/f'{stem}.jsonl').exists():
            raise FileExistsError(stem)
        if a.variant != 'V0':
            regression = json.loads((run/f'{a.model}_{a.task}_V0.regression.json').read_text())
            if regression['n_compared'] != COUNTS[a.task] or regression['prediction_mismatches']:
                raise ValueError('Full V0 historical prediction regression must pass before V1/V2')
        # Prevent implicit network downloads; use the original loader unchanged.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        from src.model_loader import load_model_and_tokenizer, get_model_name_from_config
        from src.evaluator import evaluate_task
        name = get_model_name_from_config(ROOT/'config.yaml', a.model)
        expected_commit = json.loads((run/'cache_revisions.json').read_text())[a.model]
        if not expected_commit or cache_revisions()[a.model] != expected_commit:
            raise ValueError('Missing/changed cached main revision since dry-run')
        metadata = {'model_key': a.model, 'checkpoint': name, 'variant': a.variant, 'task': a.task,
            'started_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
            'platform': platform.platform(), 'offline': True, 'requested_revision': None,
            'revision_limitation': 'Historical config does not pin revisions; verify cached commits before formal execution.',
            'packages': {x: importlib.metadata.version(x) for x in ('torch','transformers','bitsandbytes','accelerate','numpy','PyYAML')},
            'source_hashes': {x: sha(ROOT/x) for x in ('config.yaml','src/scoring.py','src/evaluator.py','src/model_loader.py', 'src/pub_verbalization.py','scripts/run_pub_verbalization.py')},
            'data_sha256': sha(ROOT/f'data/processed/{a.task}_converted.jsonl'),
            'candidate_mapping': VARIANTS[a.task], 'n': len(samples),
            'scoring': 'mean candidate token conditional log probability; separate tokenization; first-index ties',
            'quantization': {'bits':4,'type':'nf4','double_quant':True,'compute_dtype':'float16'},
            'bootstrap': {'resamples':10000,'seed':42,'alignment':'sample ID; shared draws across variants/families'}}
        dump(run/f'{stem}.started.json', metadata)
        model, tokenizer = load_model_and_tokenizer(name, load_in_4bit=True)
        metadata['resolved_model_commit'] = getattr(model.config, '_commit_hash', None)
        if metadata['resolved_model_commit'] != expected_commit:
            raise ValueError('Loaded model commit differs from frozen cache reference')
        metadata['tokenizer_init_kwargs'] = {k: str(v) for k,v in tokenizer.init_kwargs.items()}
        rows, accuracy = evaluate_task(model, tokenizer, overlay(samples, a.task, a.variant))
        validate_predictions(rows, samples, a.task, a.variant)
        with (run/f'{stem}.jsonl').open('x', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        if a.variant == 'V0':
            dump(run/f'{stem}.regression.json', compare_v0(rows, read_jsonl(ROOT/f'results/raw_predictions/{a.model}_{a.task}.jsonl')))
        metadata['accuracy'] = accuracy
        metadata['prediction_sha256'] = sha(run/f'{stem}.jsonl')
        dump(run/f'{stem}.metadata.json', metadata)
        print(f'{stem}: {len(rows)} samples; accuracy={accuracy}')
    else:
        tasks = [a.task] if a.task else list(COUNTS)
        summaries, comparisons = analyze(run, tasks)
        for task in tasks:
            for model in MODELS:
                reference = None
                regression = json.loads((run/f'{model}_{task}_V0.regression.json').read_text())
                if regression['n_compared'] != COUNTS[task] or regression['prediction_mismatches']:
                    raise ValueError('V0 prediction regression failed')
                for v in ('V0','V1','V2'):
                    stem = f'{model}_{task}_{v}'
                    meta = json.loads((run/f'{stem}.metadata.json').read_text(encoding='utf-8'))
                    if meta['prediction_sha256'] != sha(run/f'{stem}.jsonl'):
                        raise ValueError('Prediction hash mismatch')
                    if meta['n'] != COUNTS[task] or meta['data_sha256'] != sha(ROOT/f'data/processed/{task}_converted.jsonl'):
                        raise ValueError('Metadata data/count mismatch')
                    invariant = {k: meta[k] for k in ('checkpoint', 'resolved_model_commit',
                        'tokenizer_init_kwargs', 'packages', 'source_hashes', 'quantization', 'scoring')}
                    if reference is not None and invariant != reference:
                        raise ValueError('Model/tokenizer/environment/source changed between variants')
                    reference = invariant
        if a.action == 'analyze':
            tag = a.task or 'all'
            write_csv(run/f'{tag}_accuracy_flips_positive.csv', summaries)
            write_csv(run/f'{tag}_paired_bootstrap_sensitivity.csv', comparisons)
        print(f'Validated {len(summaries)} model/task/variant outputs; protected hashes unchanged.')
    check_protection()


if __name__ == '__main__':
    main()
