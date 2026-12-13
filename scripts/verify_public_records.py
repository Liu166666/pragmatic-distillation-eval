"""Release-time numerical checks; not a new inference run."""
import csv, json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODELS = ['qwen_math_7b','distill_qwen_7b','llama_8b','distill_llama_8b']
TASKS = {'task_4':2000,'task_12':2563,'task_13':1000,'task_14':458}
def read(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def idx(rows,n):
    assert len(rows)==n and len({r['id'] for r in rows})==n
    for r in rows:
        assert r['correct']==(r['label']==r['prediction'])
        assert r['prediction']==max(range(len(r['scores'])),key=r['scores'].__getitem__)
    return {r['id']:r for r in rows}
def main():
    primary={}
    for t,n in TASKS.items():
        for m in MODELS:
            primary[m,t]=idx(read(ROOT/f'results/raw_predictions/{m}_{t}.jsonl'),n)
        assert all({i:r['label'] for i,r in primary[m,t].items()}=={i:r['label'] for i,r in primary[MODELS[0],t].items()} for m in MODELS)
    print('PUB: 24,084 numerical prediction records checked')
    a=ROOT/'results/pub_verbalization/a1_v1v2_20261109'
    for t in ['task_12','task_13']:
        for m in MODELS:
            for v in ['V0','V1','V2']:
                r=idx(read(a/f'{m}_{t}_{v}.jsonl'),TASKS[t]); p=primary[m,t]
                assert set(r)==set(p) and all(r[i]['label']==p[i]['label'] for i in r)
                if v=='V0': assert all(r[i]['scores']==p[i]['scores'] and r[i]['prediction']==p[i]['prediction'] for i in r)
    print('V0–V2: 42,756 numerical prediction records checked')
    for m,c in zip(MODELS,[375,411,51,215]):
        r=read(ROOT/f'results/gsm8k/predictions/{m}_gsm8k_500.jsonl')
        assert len(r)==500 and sum(x['correct'] for x in r)==c
    print('GSM8K: 2,000 records; correct counts 375/411/51/215')
    with (ROOT/'results/error_analysis/manual_error_annotation_120_T4.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==120 and Counter(r['family'] for r in rows)=={'Qwen':60,'Llama':60}
    assert Counter(r['main_category'] for r in rows)=={'Contextual Interpretation Errors':36,'Inference Strength Errors':80,'Interpretation Precision Errors':4}
    for r in rows:
        b,d=MODELS[:2] if r['family']=='Qwen' else MODELS[2:]
        assert primary[b,'task_4'][r['id']]['correct'] and not primary[d,'task_4'][r['id']]['correct']
    print('T4: all 120 retained annotation IDs are regressions; category totals checked')
if __name__=='__main__': main()
