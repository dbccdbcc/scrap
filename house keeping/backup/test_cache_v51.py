import unittest,tempfile
from pathlib import Path
import pandas as pd
from test_v5 import fixture
from performance_v51 import historical_state
from feature_engine_v5 import FeatureEngine,matrix
class CacheTests(unittest.TestCase):
    def test_cache_parity(self):
        h=fixture().iloc[:120]; prior=h.iloc[:84]; card=h.iloc[108:120]; hist=h.iloc[:108]
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'state.pkl'; historical_state(prior,path=path)
            def cached(history): return matrix(historical_state(history,path=path).run(history.iloc[:0],card))
            def fresh(history):
                f=FeatureEngine().run(history,card); return matrix(f[~f._history].reset_index(drop=True))
            pd.testing.assert_frame_equal(cached(hist),fresh(hist)); pd.testing.assert_frame_equal(cached(hist),fresh(hist))
            changed=hist.copy(); changed.loc[changed.index[0],'pla']='6'
            pd.testing.assert_frame_equal(cached(changed),fresh(changed))
if __name__=='__main__': unittest.main()
