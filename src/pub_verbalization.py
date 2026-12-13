"""A1 overlays and paired analysis; original PUB inputs and scorer are untouched."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.data_loader import read_jsonl
from scripts.bootstrap_significance import bootstrap_deltas, ci95, sort_ids, MODEL_PAIRS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/pub_verbalization'
COUNTS = {'task_12': 2563, 'task_13': 1000}
VARIANTS = {
    'task_12': {
        'V0': ['The assumption is valid.', 'The assumption is invalid.'],
        'V1': ['Valid.', 'Invalid.'],
        'V2': ['This assumption is valid.', 'This assumption is invalid.'],
    },
    'task_13': {
        'V0': ['Yes, the statement is true.', 'No, the statement is false.'],
        'V1': ['Yes.', 'No.'],
        'V2': ['The answer is yes.', 'The answer is no.'],
    },
}
MODELS = tuple(m for p in MODEL_PAIRS for m in (p['baseline_model'], p['distill_model']))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overlay(samples, task, variant):
    """Retain every field except candidate strings and dependent answer_text."""
    result = []
    for s in samples:
        if s['task'] != task or s['candidates'] != VARIANTS[task]['V0']:
            raise ValueError('Original candidates/task differ: inspect before changing V0')
        if type(s['label']) is not int or s['label'] not in (0, 1):
            raise ValueError('Invalid gold label')
        if s['answer_text'] != s['candidates'][s['label']]:
            raise ValueError('answer_text/gold mismatch')
        candidates = list(VARIANTS[task][variant])
        result.append({**s, 'candidates': candidates, 'answer_text': candidates[s['label']]})
    return result


def load_samples(task):
    rows = read_jsonl(ROOT / f'data/processed/{task}_converted.jsonl')
    if len(rows) != COUNTS[task] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Count/ID integrity failure')
    if any(not isinstance(r['id'], str) or not r['id'] or not r['context'] for r in rows):
        raise ValueError('Missing ID/context')
    if overlay(rows, task, 'V0') != rows:
        raise ValueError('V0 input regression')
    return rows


def validate_predictions(rows, samples, task, variant):
    expected = {s['id']: s for s in overlay(samples, task, variant)}
    index = {r['id']: r for r in rows}
    if len(index) != len(rows) or index.keys() != expected.keys():
        raise ValueError('Prediction ID mismatch/duplicate')
    for key, r in index.items():
        s = expected[key]
        for field in ('task', 'phenomenon', 'label', 'candidates', 'answer_text'):
            if r[field] != s[field]:
                raise ValueError(f'{key}: {field} mismatch')
        scores = r['scores']
        if len(scores) != 2 or not np.isfinite(scores).all():
            raise ValueError('Invalid scores')
        if r['prediction'] != max(range(2), key=scores.__getitem__):
            raise ValueError('Prediction/scoring tie-break mismatch')
        if type(r['correct']) is not bool or r['correct'] != (r['prediction'] == s['label']):
            raise ValueError('Incorrect correctness field')
    return index


def compare_v0(rows, original):
    old = {r['id']: r for r in original}
    if len(old) != len(original) or any(r['id'] not in old for r in rows):
        raise ValueError('Historical ID mismatch')
    return {
        'n_compared': len(rows),
        'prediction_mismatches': sum(r['prediction'] != old[r['id']]['prediction'] for r in rows),
        'score_exact_mismatches': sum(r['scores'] != old[r['id']]['scores'] for r in rows),
        'max_absolute_score_difference': max(abs(x-y) for r in rows for x,y in zip(r['scores'], old[r['id']]['scores'])),
    }


def reserve_run(run_id):
    if not run_id or Path(run_id).name != run_id or run_id in ('.', '..') or '/' in run_id or '\\' in run_id:
        raise ValueError('run-id must be a single directory name')
    path = OUTPUT / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_statistics(base, dist, n_bootstrap=10000, seed=42):
    """Arrays must already share ID order. Same RNG stream for every variant.

    Reuse the original PUB bootstrap function. Resetting the generator recreates
    precisely the same index matrix for V0/V1/V2 (also across families).
    """
    draws = {v: bootstrap_deltas(base[v], dist[v], n_bootstrap, np.random.default_rng(seed)) for v in ('V0', 'V1', 'V2')}
    delta = {v: float(np.mean(dist[v] - base[v])) for v in draws}
    return [{
        'variant': v, 'baseline_accuracy': float(base[v].mean()),
        'distilled_accuracy': float(dist[v].mean()), 'delta_pp': delta[v]*100,
        'delta_ci_lower_pp': ci95(draws[v])[0]*100, 'delta_ci_upper_pp': ci95(draws[v])[1]*100,
        's_pp': (delta[v]-delta['V0'])*100,
        's_ci_lower_pp': ci95(draws[v]-draws['V0'])[0]*100,
        's_ci_upper_pp': ci95(draws[v]-draws['V0'])[1]*100,
        'n_bootstrap': n_bootstrap, 'seed': seed,
    } for v in draws]


def analyze(run, tasks):
    summaries, comparisons = [], []
    for task in tasks:
        samples = load_samples(task)
        ids = sort_ids({s['id'] for s in samples})
        indices = {}
        for model in MODELS:
            for v in ('V0', 'V1', 'V2'):
                rows = read_jsonl(run / f'{model}_{task}_{v}.jsonl')
                indices[model, v] = validate_predictions(rows, samples, task, v)
            for v in ('V0', 'V1', 'V2'):
                idx, original = indices[model, v], indices[model, 'V0']
                summaries.append({'task': task, 'model': model, 'variant': v, 'n': len(ids),
                    'accuracy': float(np.mean([idx[i]['correct'] for i in ids])),
                    'flip_rate_vs_v0': float(np.mean([idx[i]['prediction'] != original[i]['prediction'] for i in ids])),
                    'positive_label_selection_rate': float(np.mean([idx[i]['prediction'] == 0 for i in ids]))})
        for pair in MODEL_PAIRS:
            arrays = [{v: np.array([indices[pair[key], v][i]['correct'] for i in ids], dtype=float)
                       for v in ('V0', 'V1', 'V2')} for key in ('baseline_model', 'distill_model')]
            comparisons.extend({'task': task, 'family': pair['family'], 'n': len(ids), **r}
                               for r in paired_statistics(*arrays))
    return summaries, comparisons
