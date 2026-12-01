import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from test_v5 import fixture
from feature_engine_v5 import FeatureEngine,KEY
from research_v53 import evaluate,summarize

class Tests(unittest.TestCase):
    def test_research(self):
        raw=fixture(); raw.loc[raw.race_no==2,'course']='HV'
        extra=raw.copy(); extra['race_date']+=pd.Timedelta(days=1); extra['id']+=len(raw); raw=pd.concat([raw,extra],ignore_index=True)
        z=FeatureEngine().run(raw).sort_values(KEY+['horse_no']).reset_index(drop=True)
        a=SimpleNamespace(validation_start='2024-01-01',test_start='2024-07-01',years=5,trees=2,threads=2)
        pp,folds=evaluate(z,a); summary,breakdown,intervals=summarize(pp)
        self.assertEqual(len(summary),9); self.assertEqual(len(folds),18)
        self.assertTrue((summary.races==summary.races.iloc[0]).all())
        sums=pp[pp.experiment=='race_calibrated'].groupby(KEY).probability.sum()
        np.testing.assert_allclose(sums,3,atol=1e-8)
        self.assertTrue(pp[pp.experiment=='ensemble_50'].probability.isna().all())
        self.assertTrue(np.isfinite(intervals.ci_low).all())
        self.assertEqual(set(breakdown[breakdown.dimension=='course'].category),{'ST','HV'})
if __name__=='__main__': unittest.main()
