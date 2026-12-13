"""CPU-only paired, gold-stratified balanced-accuracy bootstrap primitives."""
from __future__ import annotations
import math
import numpy as np


def align(samples, predictions, candidate_map):
    """Align every model/variant to the same original sample IDs and labels."""
    source={s['id']:s for s in samples}
    if not samples or len(source)!=len(samples):
        raise ValueError('Empty source or duplicate source IDs')
    if any(not isinstance(i,str) or not i for i in source):
        raise ValueError('IDs must be nonempty strings')
    ids=sorted(source,key=lambda s:(0,int(s)) if s.isdigit() else (1,s))
    gold=np.array([source[i]['label'] for i in ids])
    if gold.dtype.kind not in 'iu' or set(gold.tolist())!={0,1}:
        raise ValueError('Both gold classes 0 and 1 are required')
    columns=list(predictions)
    correct=np.empty((len(ids),len(columns)),dtype=float)
    for column,key in enumerate(columns):
        rows=predictions[key]
        index={r['id']:r for r in rows}
        if len(index)!=len(rows) or index.keys()!=source.keys():
            raise ValueError('Unpaired or duplicate prediction IDs')
        variant=key[1]
        candidates=candidate_map[variant]
        for position,i in enumerate(ids):
            r,s=index[i],source[i]
            if r['label']!=s['label'] or r['task']!=s['task'] or r['candidates']!=candidates or r['answer_text']!=candidates[s['label']]:
                raise ValueError('Prediction gold/task/candidate mismatch')
            scores=r['scores']
            if len(scores)!=2 or not all(math.isfinite(x) for x in scores):
                raise ValueError('Invalid candidate scores')
            if type(r['prediction']) is not int or r['prediction']!=max(range(2),key=scores.__getitem__):
                raise ValueError('Prediction/scoring mismatch')
            value=r['prediction']==s['label']
            if type(r['correct']) is not bool or r['correct']!=value:
                raise ValueError('Correctness mismatch')
            correct[position,column]=value
    return ids,gold,columns,correct


def point_metrics(gold,correct):
    gold=np.asarray(gold)
    correct=np.asarray(correct,dtype=float)
    if correct.ndim!=2 or len(gold)!=len(correct) or set(gold.tolist())!={0,1}:
        raise ValueError('Invalid shapes or missing gold class')
    if not np.isin(correct,[0.,1.]).all():
        raise ValueError('Correctness must be binary')
    positive=correct[gold==0].mean(axis=0)
    negative=correct[gold==1].mean(axis=0)
    return {'accuracy':correct.mean(axis=0),'positive_recall':positive,
            'negative_recall':negative,'balanced_accuracy':(positive+negative)/2}


def shared_indices(gold,n_bootstrap=10000,seed=42):
    """Generate positive draws first, then negative draws, once per task.

    Entries are global row indices, not separate indices per model or variant.
    A replicate samples n_positive positive IDs and n_negative negative IDs.
    """
    gold=np.asarray(gold)
    if set(gold.tolist())!={0,1} or n_bootstrap<1:
        raise ValueError('Both strata and positive resample count are required')
    pos=np.flatnonzero(gold==0)
    neg=np.flatnonzero(gold==1)
    rng=np.random.default_rng(seed)
    return (pos[rng.integers(0,len(pos),size=(n_bootstrap,len(pos)))],
            neg[rng.integers(0,len(neg),size=(n_bootstrap,len(neg)))])


def bootstrap_balanced(gold,correct,positive_indices,negative_indices):
    """Apply the same stratified ID draws to every correctness column."""
    gold=np.asarray(gold)
    correct=np.asarray(correct,dtype=float)
    point_metrics(gold,correct)
    pos,neg=np.asarray(positive_indices),np.asarray(negative_indices)
    if pos.ndim!=2 or neg.ndim!=2 or len(pos)!=len(neg) or not len(pos):
        raise ValueError('Invalid resampling matrix shape')
    if pos.shape[1]!=np.sum(gold==0) or neg.shape[1]!=np.sum(gold==1):
        raise ValueError('Resampling must preserve each original stratum size')
    if pos.dtype.kind not in 'iu' or neg.dtype.kind not in 'iu':
        raise ValueError('Indices must be integers')
    if min(pos.min(),neg.min())<0 or max(pos.max(),neg.max())>=len(gold):
        raise ValueError('Resampling index out of bounds')
    if not (np.all(gold[pos]==0) and np.all(gold[neg]==1)):
        raise ValueError('Resampling crossed gold-label strata')
    draws=np.empty((len(pos),correct.shape[1]),dtype=float)
    for column in range(correct.shape[1]):
        draws[:,column]=0.5*(correct[pos,column].mean(axis=1)+correct[neg,column].mean(axis=1))
    return draws


def ci95(draws):
    lower,upper=np.percentile(draws,[2.5,97.5],method='linear')
    return float(lower),float(upper)


def contrast(draws,base,distilled,base_v0,distilled_v0):
    """Return pp Delta and paired change from the same replicate's V0 gap."""
    delta=100*(draws[:,distilled]-draws[:,base])
    reference=100*(draws[:,distilled_v0]-draws[:,base_v0])
    return delta,delta-reference


def support(lower,upper):
    if lower>0:return 'distilled_higher'
    if upper<0:return 'base_higher'
    return 'not_distinguished_from_zero'
