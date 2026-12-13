"""Independent hand/scalar/enumeration checks; no models or GPU libraries."""
import itertools
import unittest
import numpy as np
from balanced_stats import align,point_metrics,shared_indices,bootstrap_balanced,ci95,contrast,support


def scalar_ba(gold,correct,indices):
    recalls=[]
    for label in (0,1):
        selected=[i for i in indices if gold[i]==label]
        recalls.append(sum(correct[i] for i in selected)/len(selected))
    return sum(recalls)/2


def scalar_percentile(values,q):
    values=sorted(values)
    position=(len(values)-1)*q
    i=int(position)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(position-i)


class BalancedStatisticsTests(unittest.TestCase):
    def test_hand_calculated_imbalanced_metrics(self):
        m=point_metrics([0,0,0,1],np.array([[1,1],[1,1],[1,0],[0,1]]))
        np.testing.assert_allclose(m['accuracy'],[.75,.75])
        np.testing.assert_allclose(m['balanced_accuracy'],[.5,5/6])
        np.testing.assert_allclose(m['positive_recall'],[1,2/3])
        np.testing.assert_allclose(m['negative_recall'],[0,1])

    def test_exhaustive_stratified_distribution_against_scalar_reference(self):
        gold=[0,0,1,1]
        correct=np.array([[1,1,0],[0,1,1],[1,0,1],[0,0,1]])
        pairs=list(itertools.product(itertools.product([0,1],repeat=2),itertools.product([2,3],repeat=2)))
        pos=np.array([p for p,n in pairs]);neg=np.array([n for p,n in pairs])
        actual=bootstrap_balanced(gold,correct,pos,neg)
        expected=[[scalar_ba(gold,correct[:,c],list(p)+list(n)) for c in range(3)] for p,n in pairs]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-15)
        delta=100*(actual[:,1]-actual[:,0])
        direct=[100*(r[1]-r[0]) for r in expected]
        np.testing.assert_allclose(ci95(delta),[scalar_percentile(direct,.025),scalar_percentile(direct,.975)])

    def test_rng_reproducibility_and_fixed_gold_strata(self):
        gold=np.array([1,0,0,1,0])
        a,b=shared_indices(gold,10000,42)
        c,d=shared_indices(gold,10000,42)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
        self.assertEqual(a.shape,(10000,3));self.assertEqual(b.shape,(10000,2))
        self.assertTrue(np.all(gold[a]==0));self.assertTrue(np.all(gold[b]==1))
        self.assertFalse(np.array_equal(a,shared_indices(gold,10000,43)[0]))

    def test_pairing_identical_models_and_variants(self):
        gold=np.array([0,0,1,1])
        c=np.array([[1,1,1,1],[0,0,0,0],[0,0,0,0],[1,1,1,1]])
        p,n=shared_indices(gold,100,42)
        draws=bootstrap_balanced(gold,c,p,n)
        delta,s=contrast(draws,0,1,2,3)
        self.assertEqual(ci95(delta),(0,0));self.assertEqual(ci95(s),(0,0))

    def test_gap_change_is_paired_not_independent(self):
        gold=[0,0,1,1]
        c=np.array([[0,1,0,0],[0,1,0,0],[0,1,0,0],[0,1,0,0]])
        p,n=shared_indices(gold,100,42)
        draws=bootstrap_balanced(gold,c,p,n)
        delta,s=contrast(draws,2,3,0,1)
        np.testing.assert_array_equal(delta,np.zeros(100))
        np.testing.assert_array_equal(s,np.full(100,-100.))
        self.assertEqual(ci95(s),(-100,-100))

    def test_pairing_variable_contrasts_against_scalar(self):
        gold=[0,0,1,1]
        c=np.array([[1,0,0,1],[0,1,0,0],[1,1,0,1],[0,1,1,0]])
        p,n=shared_indices(gold,31,42)
        delta,s=contrast(bootstrap_balanced(gold,c,p,n),2,3,0,1)
        for r,(pp,nn) in enumerate(zip(p,n)):
            ba=[scalar_ba(gold,c[:,i],list(pp)+list(nn)) for i in range(4)]
            self.assertAlmostEqual(delta[r],100*(ba[3]-ba[2]))
            self.assertAlmostEqual(s[r],100*((ba[3]-ba[2])-(ba[1]-ba[0])))

    def test_alignment_order_and_rejections(self):
        samples=[{'id':'10','label':1,'task':'x'},{'id':'2','label':0,'task':'x'}]
        candidates={'V0':['positive','negative']}
        rows=[{**s,'candidates':candidates['V0'],'answer_text':candidates['V0'][s['label']],
               'prediction':s['label'],'correct':True,'scores':[1,0] if s['label']==0 else [0,1]} for s in samples]
        a=align(samples,{('base','V0'):rows},candidates)
        b=align(samples[::-1],{('base','V0'):rows[::-1]},candidates)
        self.assertEqual(a[0],['2','10']);np.testing.assert_array_equal(a[3],b[3])
        with self.assertRaises(ValueError):align(samples,{('base','V0'):[rows[0],rows[0]]},candidates)
        bad=[{**rows[0],'label':0},rows[1]]
        with self.assertRaises(ValueError):align(samples,{('base','V0'):bad},candidates)

    def test_invalid_strata_and_missing_class_rejected(self):
        with self.assertRaises(ValueError):shared_indices([0,0],10,42)
        with self.assertRaises(ValueError):point_metrics([0,1],[[1],[.5]])
        with self.assertRaises(ValueError):bootstrap_balanced([0,1],[[1],[0]],np.array([[1]]),np.array([[0]]))
        with self.assertRaises(ValueError):bootstrap_balanced([0,1],[[1],[0]],np.array([[0,0]]),np.array([[1]]))

    def test_zero_endpoint_does_not_exclude_zero(self):
        self.assertEqual(support(0,1),'not_distinguished_from_zero')
        self.assertEqual(support(-1,0),'not_distinguished_from_zero')
        self.assertEqual(support(.01,1),'distilled_higher')
        self.assertEqual(support(-1,-.01),'base_higher')


if __name__=='__main__':unittest.main()
