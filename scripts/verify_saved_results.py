"""CPU-only verification of the retained thesis data and predictions; no model downloads."""
from pathlib import Path
import sys, csv, json, math, hashlib, re
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
A=ROOT/'results/pub_verbalization/a1_v1v2_20261109'
B=ROOT/'results/pub_verbalization/a1_balanced_statistics'
sys.path.insert(0,str(B))
from balanced_stats import align,point_metrics,shared_indices,bootstrap_balanced,contrast,ci95
from src.pub_verbalization import analyze,MODELS,VARIANTS,COUNTS,compare_v0
from src.task_converter import CONVERTERS
from scripts.extract_regression_cases import collect_outputs,historical_sample_keys

def read(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def close(a,b): assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-10),(a,b)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    tasks={'task_4':2000,'task_12':2563,'task_13':1000,'task_14':458}
    for t,n in tasks.items():
        samples=read(ROOT/f'data/processed/{t}_converted.jsonl')
        assert len(samples)==n and CONVERTERS[t](read(ROOT/f'data/raw/{t}.jsonl'))==samples
        source={r['id']:r for r in samples}
        assert len(source)==n
        for m in MODELS:
            pred=read(ROOT/f'results/raw_predictions/{m}_{t}.jsonl')
            assert len(pred)==n and {r['id'] for r in pred}==source.keys()
            for r in pred:
                s=source[r['id']]
                assert all(r[k]==s[k] for k in ('label','candidates','answer_text','task'))
                assert r['prediction']==max(range(len(r['scores'])),key=r['scores'].__getitem__)
                assert r['correct']==(r['prediction']==r['label'])
    print('PUB: 6,021 converted examples and 24,084 original predictions validated.')
    total=0
    for t,n in COUNTS.items():
        for m in MODELS:
            folder='v0_full_20261109' if 'qwen' in m else 'v0_llama_resume_20261109_1847'
            p=ROOT/f'results/pub_verbalization/{folder}/{m}_{t}_V0.jsonl'
            original=read(ROOT/f'results/raw_predictions/{m}_{t}.jsonl')
            result=compare_v0(read(p),original)
            assert result['n_compared']==n and result['prediction_mismatches']==result['score_exact_mismatches']==0
            assert compare_v0(read(A/f'{m}_{t}_V0.jsonl'),original)==result
            for v in ('V0','V1','V2'):
                pred=A/f'{m}_{t}_{v}.jsonl'; meta=json.loads((A/f'{m}_{t}_{v}.metadata.json').read_text())
                assert digest(pred)==meta['prediction_sha256']
            total+=n
    assert total==14252
    print('V0 rerun: 14,252 predictions and 28,504 candidate scores match exactly (saved files).')
    _, ordinary=analyze(A,list(COUNTS))
    saved={(r['task'],r['family'],r['variant']):r for r in table(A/'all_paired_bootstrap_sensitivity.csv')}
    for r in ordinary:
        s=saved[r['task'],r['family'],r['variant']]
        for k in ('baseline_accuracy','distilled_accuracy','delta_pp','delta_ci_lower_pp','delta_ci_upper_pp','s_pp'):close(r[k],s[k])
    print('V0–V2: all 12 ordinary-accuracy comparisons and bootstrap intervals recomputed.')
    ba={(r['task'],r['family'],r['variant']):r for r in table(B/'paired_bootstrap_balanced_accuracy.csv')}
    for t in COUNTS:
        samples=read(ROOT/f'data/processed/{t}_converted.jsonl')
        preds={(m,v):read(A/f'{m}_{t}_{v}.jsonl') for m in MODELS for v in ('V0','V1','V2')}
        ids,gold,cols,correct=align(samples,preds,VARIANTS[t]); point=point_metrics(gold,correct)
        pos,neg=shared_indices(gold,10000,42); draws=bootstrap_balanced(gold,correct,pos,neg)
        for fam,b,d in [('Qwen',MODELS[0],MODELS[1]),('Llama',MODELS[2],MODELS[3])]:
            for v in ('V0','V1','V2'):
                i,j=cols.index((b,v)),cols.index((d,v)); x=ba[t,fam,v]
                close(point['balanced_accuracy'][i],x['base_balanced_accuracy']);close(point['balanced_accuracy'][j],x['distilled_balanced_accuracy'])
                delta,_=contrast(draws,i,j,cols.index((b,'V0')),cols.index((d,'V0'))); lo,hi=ci95(delta)
                close(lo,x['ci_lower_pp']);close(hi,x['ci_upper_pp']);close(100*(point['balanced_accuracy'][j]-point['balanced_accuracy'][i]),x['delta_balanced_accuracy_pp'])
    print('Balanced accuracy: all 12 gold-stratified paired bootstrap intervals recomputed.')
    gsm=read(ROOT/'data/gsm8k/gsm8k_500.jsonl'); raw=read(ROOT/'data/raw/gsm8k_test.jsonl')
    assert len(gsm)==500 and len(raw)==1319
    for s,r in zip(gsm,raw):assert s['question']==r['question'] and s['answer']==r['answer']
    # Use the exact numerical extraction regex from the inference script (no GPU imports).
    number_re=re.compile(r'[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)')
    expected=dict(zip(MODELS,[375,411,51,215]))
    for m in MODELS:
        rows=read(ROOT/f'results/gsm8k/predictions/{m}_gsm8k_500.jsonl'); assert len(rows)==500
        for s,r in zip(gsm,rows):
            assert s['question']==r['question'] and s['id']==r['id'] and s['final_answer']==r['gold_final_answer']
            matches=number_re.findall(r['model_output'].rsplit('####',1)[-1]); ans=matches[-1].replace(',','').replace(' ','').strip() if matches else None
            assert ans==r['predicted_final_answer'] and r['correct']==(ans==r['gold_final_answer'].replace(',','').replace(' ','').strip())
        assert sum(r['correct'] for r in rows)==expected[m]
    print('GSM8K: 2,000 saved answers checked; correct counts 375/411/51/215.')
    _, regressions,_=collect_outputs(ROOT/'results/raw_predictions',ROOT/'data/processed')
    rows=table(ROOT/'results/error_analysis/manual_error_annotation_120_T4.csv')
    assert len(rows)==120 and historical_sample_keys(regressions)=={(r['family'],str(r['id'])) for r in rows}
    index={(r['family'],str(r['id'])):r for r in regressions if r['task']=='task_4'}
    assert Counter(f for f,i in index)=={'Qwen':210,'Llama':291}
    for r in rows:
        original=index[r['family'],r['id']]
        for k in ('context','gold_text','baseline_prediction_text','distill_prediction_text'):assert r[k]==original[k]
    assert Counter(r['main_category'] for r in rows)=={'Contextual Interpretation Errors':36,'Inference Strength Errors':80,'Interpretation Precision Errors':4}
    print('T4: 501 regression cases, 120 original sample IDs and category totals verified.')

if __name__=='__main__':main()
