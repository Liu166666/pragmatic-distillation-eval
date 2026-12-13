import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src import pub_verbalization as a1
from scripts.run_pub_verbalization import audit


class A1Tests(unittest.TestCase):
    def test_full_data_and_historical_predictions(self):
        report = audit()
        self.assertEqual([report[t]['n'] for t in a1.COUNTS], [2563, 1000])

    def test_variants_only_change_candidates_and_answer(self):
        for task in a1.COUNTS:
            path = a1.ROOT/f'data/processed/{task}_converted.jsonl'
            before = a1.sha(path)
            samples = a1.load_samples(task)
            snapshot = copy.deepcopy(samples)
            for v in ('V0','V1','V2'):
                derived = a1.overlay(samples, task, v)
                for s, d in zip(samples, derived):
                    self.assertEqual(d['candidates'], a1.VARIANTS[task][v])
                    self.assertEqual(d['answer_text'], d['candidates'][s['label']])
                    for key in set(s)-{'candidates','answer_text'}:
                        self.assertEqual(s[key], d[key])
                if v == 'V0':
                    self.assertEqual(derived, samples)
            self.assertEqual(samples, snapshot)
            self.assertEqual(a1.sha(path), before)
        self.assertEqual(a1.VARIANTS['task_12']['V1'], ['Valid.', 'Invalid.'])
        self.assertEqual(a1.VARIANTS['task_13']['V2'], ['The answer is yes.', 'The answer is no.'])

    def test_alignment_and_invalid_fields(self):
        samples = a1.load_samples('task_13')[:2]
        rows = [{**s, 'prediction':s['label'], 'correct':True,
                 'scores': [0., -1.] if s['label']==0 else [-1., 0.]} for s in samples]
        self.assertEqual(set(a1.validate_predictions(rows[::-1], samples, 'task_13', 'V0')), {s['id'] for s in samples})
        with self.assertRaises(ValueError):
            a1.validate_predictions([rows[0], rows[0]], samples, 'task_13', 'V0')
        bad = copy.deepcopy(rows)
        bad[0]['label'] = 1-bad[0]['label']
        with self.assertRaises(ValueError):
            a1.validate_predictions(bad, samples, 'task_13', 'V0')

    def test_bootstrap_shared_draws_and_s(self):
        base = {v:np.array([0.,1.,0.,1.]) for v in ('V0','V1','V2')}
        dist = {'V0':np.array([1.,1.,0.,0.]), 'V1':np.ones(4), 'V2':np.array([1.,1.,0.,0.])}
        actual = a1.paired_statistics(base, dist)
        self.assertEqual(actual, a1.paired_statistics(base, dist))
        ids = np.random.default_rng(42).integers(0,4,size=(10000,4))
        expected = ((dist['V1']-base['V1'])-(dist['V0']-base['V0']))[ids].mean(axis=1)*100
        self.assertEqual(actual[1]['s_pp'], 50.)
        self.assertAlmostEqual(actual[1]['s_ci_lower_pp'], np.percentile(expected,2.5))
        self.assertAlmostEqual(actual[1]['s_ci_upper_pp'], np.percentile(expected,97.5))
        self.assertEqual(actual[2]['s_ci_lower_pp'], 0.)
        self.assertEqual(actual[2]['s_ci_upper_pp'], 0.)

    def test_run_output_exclusive(self):
        with tempfile.TemporaryDirectory() as d, patch.object(a1, 'OUTPUT', Path(d)):
            run = a1.reserve_run('one')
            a1.dump(run/'test.json', {'ok':True})
            with self.assertRaises(FileExistsError):
                a1.reserve_run('one')
            with self.assertRaises(FileExistsError):
                a1.dump(run/'test.json', {})
            self.assertNotEqual(run, a1.reserve_run('two'))
            with self.assertRaises(ValueError):
                a1.reserve_run('../outside')

    def test_analysis_all_models_variants_id_order(self):
        samples = a1.load_samples('task_13')[:3]
        with tempfile.TemporaryDirectory() as d, patch.object(a1, 'load_samples', return_value=samples):
            run = Path(d)
            for model in a1.MODELS:
                for v in ('V0', 'V1', 'V2'):
                    rows = []
                    for i, s in enumerate(a1.overlay(samples, 'task_13', v)):
                        pred = s['label'] if v != 'V1' else 1-s['label']
                        rows.append({**s, 'prediction':pred, 'correct':pred==s['label'],
                                     'scores':[0.,-1.] if pred==0 else [-1.,0.]})
                    path = run/f'{model}_task_13_{v}.jsonl'
                    import json
                    path.write_text('\n'.join(json.dumps(r) for r in rows[::-1]), encoding='utf-8')
            summary, stats = a1.analyze(run, ['task_13'])
            self.assertEqual(len(summary), 12)
            self.assertEqual(len(stats), 6)
            self.assertTrue(all(s['delta_pp']==0 and s['s_pp']==0 for s in stats))
            self.assertTrue(all(s['flip_rate_vs_v0']==1 for s in summary if s['variant']=='V1'))

    def test_evaluator_v0_call_and_ties(self):
        from src.evaluator import evaluate_task
        from src.scoring import score_candidates
        sample = a1.load_samples('task_12')[:1]
        with patch('src.evaluator.score_candidates', return_value=[-2.,-2.]) as scorer:
            direct, _ = evaluate_task(None, None, sample)
            original_call = scorer.call_args
            derived, _ = evaluate_task(None, None, a1.overlay(sample,'task_12','V0'))
            self.assertEqual(original_call, scorer.call_args)
            self.assertEqual(direct, derived)
            self.assertEqual(derived[0]['prediction'], 0)
        import src.evaluator
        self.assertIs(src.evaluator.score_candidates, score_candidates)


if __name__ == '__main__':
    unittest.main()
