import unittest
import pandas as pd
import numpy as np
from diagnostics_v551 import make_diagnostics,matched_outcomes,band
class Tests(unittest.TestCase):
    def setUp(self):
        self.d=pd.DataFrame({'race_date':['2026-12-02']*4,'course_raw':['HV']*4,'race_no':[1]*4,'horse_no':[1,2,3,4],'horse':['A','B','C','D'],'jockey':['J']*4,'proba_top3':[.6,.5,.4,.3],'rank_in_race':[1,2,3,4]})
    def test_diagnostics(self):
        original=self.d.copy(); r=make_diagnostics(self.d,[1,2,0,-1],{band(.6):(10,6)})
        pd.testing.assert_frame_equal(original,self.d)
        self.assertAlmostEqual(r.race_adjusted_probability.sum(),3)
        self.assertTrue(r.race_adjusted_probability.is_monotonic_decreasing)
        self.assertAlmostEqual(r.first_second_gap.iloc[0],.1)
        self.assertEqual(r.agreement.iloc[0],'disagree');self.assertEqual(r.historical_n.iloc[0],10)
        self.assertEqual(r.historical_hit_rate.iloc[0],.6)
    def test_missing_ranker(self):
        r=make_diagnostics(self.d);self.assertTrue(r.ranker_rank.isna().all());self.assertTrue(r.agreement.eq('unknown').all())
    def test_match(self):
        d=make_diagnostics(self.d);d['prediction_run_id']='one'
        a=d.copy();a['actual_position']=[1,2,3,4];a['actual_top3']=[1,1,1,0]
        e=d[['race_date','course_raw','race_no','prediction_run_id']].head(1).copy();e['status']='Evaluated'
        self.assertEqual(len(matched_outcomes(d,a,e)),4)
        e['prediction_run_id']='other';self.assertEqual(len(matched_outcomes(d,a,e)),0)
if __name__=='__main__':unittest.main()
