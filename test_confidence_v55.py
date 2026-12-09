import unittest,tempfile
from pathlib import Path
import pandas as pd
from confidence_v55 import paper_summary,stats
class Tests(unittest.TestCase):
    def test_stats(self):
        r=stats(pd.DataFrame({'probability':[.8,.2],'top3':[1,0]})); self.assertEqual(r['hits'],1); self.assertAlmostEqual(r['brier'],.04)
    def test_paper(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'ledger.csv'; pd.DataFrame({'selection_id':['a','b','c'],'settled_at':['2026-01-01','2026-01-02','2026-01-03'],'stake':[1,1,1],'gross_return':[0,3,1],'settlement_source':['test']*3,'status':['settled','settled','void']}).to_csv(p,index=False)
            _,r=paper_summary(p); self.assertEqual(r['net'],1); self.assertEqual(r['max_drawdown'],1); self.assertEqual(r['roi'],.5)
if __name__=='__main__': unittest.main()
