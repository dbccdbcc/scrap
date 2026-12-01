import unittest
import pandas as pd
from prediction_history_v54 import evaluate_frames

class HistoryTests(unittest.TestCase):
    def frames(self):
        a=[]; b=[]
        for i in range(1,5):
            b.append(dict(race_date='2026-12-02',course='HV',race_no=1,horse_no=str(i),horse=f'HORSE {i} (A{i})',pla=str(i)))
            for run,stamp,rank in [('early','2026-11-30T12:00:00Z',5-i),('latest','2026-12-01T15:59:00Z',i),('late','2026-12-01T16:00:00Z',5-i)]:
                a.append(dict(archive_id=len(a)+1,race_date='2026-12-02',course_raw='HV',race_no=1,horse_no=i,horse=f'HORSE {i}',prediction_run_id=run,predicted_at=stamp,model_id='m',rank_in_race=rank,proba_top3=.7))
        return pd.DataFrame(a),pd.DataFrame(b)
    def test_latest_and_cutoff(self):
        a,b=self.frames(); r,d=evaluate_frames(a,b)
        self.assertEqual(r.iloc[0].prediction_run_id,'latest'); self.assertEqual(r.iloc[0].precision_at_3,1); self.assertEqual(len(d),4)
    def test_same_day_only(self):
        a,b=self.frames(); r,d=evaluate_frames(a[a.prediction_run_id=='late'],b)
        self.assertEqual(r.iloc[0].status,'No pre-date snapshot'); self.assertTrue(d.empty)
    def test_pending(self):
        a,b=self.frames(); r,d=evaluate_frames(a,b.iloc[:0]); self.assertEqual(r.iloc[0].status,'Pending results')
    def test_partial(self):
        a,b=self.frames(); r,d=evaluate_frames(a,b.iloc[:3]); self.assertEqual(r.iloc[0].status,'Starter mismatch')
    def test_scratch(self):
        a,b=self.frames(); b.loc[3,'pla']='WV'; r,d=evaluate_frames(a,b); self.assertEqual(r.iloc[0].status,'Evaluated'); self.assertEqual(len(d),3)
    def test_name_mismatch(self):
        a,b=self.frames(); b.loc[0,'horse']='OTHER'; r,d=evaluate_frames(a,b); self.assertEqual(r.iloc[0].status,'Identity mismatch or incomplete finish')
    def test_nonfinish(self):
        a,b=self.frames(); b.loc[3,'pla']='DNF'; r,d=evaluate_frames(a,b); self.assertEqual(r.iloc[0].status,'Evaluated'); self.assertEqual(d.actual_top3.sum(),3)
    def test_empty(self):
        a,b=self.frames(); r,d=evaluate_frames(a.iloc[:0],b); self.assertTrue(r.empty)
    def test_duplicates(self):
        a,b=self.frames(); r,d=evaluate_frames(a,pd.concat([b,b.iloc[:1]])); self.assertEqual(r.iloc[0].status,'Incomplete or ambiguous results')
if __name__=='__main__': unittest.main()
