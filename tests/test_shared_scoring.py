# Shared scorer checks retained from an archived test; original preserved byte-for-byte.
import unittest
import torch
from types import SimpleNamespace
from src.scoring import compute_normalized_log_likelihood

class Tokenizer:
    all_special_ids=[9]
    def __call__(self,text,add_special_tokens=False,return_tensors=None):
        assert add_special_tokens is False
        ids=[ord(c)-97 for c in text]
        return {'input_ids':torch.tensor([ids]) if return_tensors else ids}
    def decode(self,ids,**kwargs): return ''.join(chr(i+97) for i in ids)
    def convert_ids_to_tokens(self,ids):return [chr(i+97) for i in ids]

class Model(torch.nn.Module):
    def forward(self,ids):
        self.seen=ids.clone()
        logits=torch.arange(ids.shape[1]*10,dtype=torch.float32).reshape(1,ids.shape[1],10)
        logits[:,1,2]=25
        logits[:,2,3]=35
        self.logits=logits
        return SimpleNamespace(logits=logits)

class LikelihoodTests(unittest.TestCase):
    def test_candidate_only_causal_mean(self):
        model=Model();tok=Tokenizer()
        score=compute_normalized_log_likelihood(model,tok,'ab','cd')
        expected=torch.stack([model.logits[0,1].log_softmax(-1)[2],model.logits[0,2].log_softmax(-1)[3]]).mean().item()
        self.assertAlmostEqual(score,expected,places=6)
        self.assertEqual(model.seen.tolist(),[[0,1,2,3]])
    def test_empty_scoring_rejected(self):
        with self.assertRaises(ValueError):compute_normalized_log_likelihood(Model(),Tokenizer(),'ab','')
if __name__=='__main__':unittest.main()
