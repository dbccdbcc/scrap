import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from race_schedule_v541 import parse_card,record
from prediction_history_v54 import evaluate_frames
from safe_csv_v541 import export_csv
from test_history_v54 import HistoryTests

class UpgradeTests(unittest.TestCase):
    def test_schedule_parser(self):
        body='Race 3 - TAI TAM HANDICAP\nWednesday, December 02, 2026, Happy Valley, 19:40\nTurf'
        self.assertEqual(str(parse_card(body,'2026-12-02','HV',3)['scheduled_utc']),'2026-12-02 11:40:00')
        for day,course,race in [('2026-12-03','HV',3),('2026-12-02','ST',3),('2026-12-02','HV',2)]:
            with self.assertRaises(ValueError): parse_card(body,day,course,race)
    def test_same_day_and_exact_cutoff(self):
        a,b=HistoryTests().frames(); a.loc[a.prediction_run_id=='late','predicted_at']='2026-12-01T22:59:20Z'
        schedule=pd.DataFrame([record('2026-12-02','HV',1,'18:40','source')]); r,d=evaluate_frames(a,b,schedule)
        self.assertEqual(r.iloc[0].prediction_run_id,'late'); self.assertEqual(len(d),4)
        a.loc[a.prediction_run_id=='late','predicted_at']='2026-12-02T10:40:00Z'
        r,d=evaluate_frames(a,b,schedule); self.assertEqual(r.iloc[0].prediction_run_id,'latest')
    def test_missing_schedule(self):
        a,b=HistoryTests().frames(); r,d=evaluate_frames(a[a.prediction_run_id=='late'],b,pd.DataFrame())
        self.assertEqual(r.iloc[0].status,'No pre-date snapshot')
    def test_locked_csv(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'output.csv'; path.write_text('old'); original=os.replace
            def replace(src,dst):
                if Path(dst)==path: raise PermissionError('locked')
                return original(src,dst)
            with patch('safe_csv_v541.os.replace',side_effect=replace): alt=export_csv(pd.DataFrame({'a':[1]}),path)
            self.assertNotEqual(alt,path); self.assertEqual(path.read_text(),'old'); self.assertEqual(pd.read_csv(alt).a.tolist(),[1]); self.assertFalse(list(Path(d).glob('*.tmp')))
if __name__=='__main__': unittest.main()
