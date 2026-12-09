import unittest
from types import SimpleNamespace
import pandas as pd
import numpy as np
from test_v5 import fixture
from research_v6 import enhanced,build,evaluate,market_groups
class Tests(unittest.TestCase):
    def test_no_same_day_leakage(self):
        raw=fixture().iloc[:48].copy(); d=raw.race_date.max(); a=enhanced(raw); raw.loc[raw.race_date==d,'pla']='6'; b=enhanced(raw); pd.testing.assert_frame_equal(a,b)
    def test_future_suffix_invariance(self):
        raw=fixture().iloc[:48]; a=enhanced(raw.iloc[:36]); b=enhanced(raw); pd.testing.assert_frame_equal(a,b.iloc[:len(a)].reset_index(drop=True))
    def test_models(self):
        z=build(fixture()); a=SimpleNamespace(validation_start='2024-01-01',test_start='2024-04-01',years=5,trees=3,threads=2); p,f=evaluate(z,a); self.assertEqual(p.experiment.nunique(),7); self.assertTrue(p.probability.between(0,1).all()); self.assertFalse(market_groups(p).empty); q=p[p.experiment=='v6_ensemble_adjusted']; np.testing.assert_allclose(q.groupby(['race_date','course','race_no']).probability.sum(),3,atol=1e-6)
if __name__=='__main__': unittest.main()
