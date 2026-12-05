"""Offline checks against the saved experiment predictions; requires local artifacts."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from PIL import Image
from scripts.food_pipeline import FoodPipeline, METHODS

ROOT=Path(__file__).resolve().parents[1]
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline=FoodPipeline(ROOT,device='cpu')

    def test_saved_test_prediction_parity(self):
        p=self.pipeline
        quotas=dict.fromkeys(p.classes+p.metadata['unknown_test_classes'],250)
        key=hashlib.sha256(json.dumps([p.backbone_sha,p.metadata['revision'],'validation',quotas],
                                     sort_keys=True).encode()).hexdigest()[:16]
        with np.load(ROOT/f'data/experiment_features/{key}.npz',allow_pickle=False) as z:
            result=p.predict_features(z['x'])
            lookup=dict(zip(z['indices'].tolist(),result))
        predictions=pd.read_csv(ROOT/'results/additional_detectors/test_predictions.csv')
        for row in predictions.itertuples():
            actual=lookup[row.source_index][row.method]
            self.assertAlmostEqual(actual['unknown_score'],row.score,places=5)
            self.assertEqual(actual['candidate_label'],row.predicted_known_class)
            self.assertEqual(actual['rejected'],row.rejected)

    def test_image_path_and_pil(self):
        # Synthetic image exercises preprocessing/inference only, not accuracy.
        import tempfile
        image=Image.new('RGB',(120,80),(90,120,70))
        a=self.pipeline.predict_image(image,'all')
        self.assertEqual(set(a),set(METHODS))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'smoke.png'; image.save(path)
            b=self.pipeline.predict_image(path,'softmax')
        self.assertEqual(a['softmax'],b)
        for v in a.values():
            self.assertEqual(v['rejected'],v['unknown_score']>v['threshold'])
            self.assertEqual(v['label'],'Unknown food' if v['rejected'] else v['candidate_label'])

    def test_majority_vote(self):
        from itertools import product
        for flags in product([False, True], repeat=5):
            decisions={m: dict(rejected=f, candidate_label='pizza') for m,f in zip(METHODS,flags)}
            result=self.pipeline.majority_vote(decisions)
            self.assertEqual(result['rejected'],sum(flags)>=3)
            self.assertEqual(result['label'],'Unknown food' if sum(flags)>=3 else 'pizza')
        with self.assertRaises(ValueError): self.pipeline.majority_vote({})

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): self.pipeline.predict_image(Image.new('RGB',(10,10)),'bad')
        with self.assertRaises(TypeError): self.pipeline.predict_image(None)
        with self.assertRaises(ValueError): self.pipeline.predict_features(np.zeros((1,5)))

if __name__=='__main__': unittest.main()
