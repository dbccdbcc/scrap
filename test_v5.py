"""Synthetic regression tests; no database connection."""
import unittest
import pandas as pd
import numpy as np
from feature_engine_v5 import FeatureEngine,matrix,lengths,seconds

def fixture():
    rows=[]
    for day in pd.date_range('2020-01-01','2026-11-01',freq='30D'):
        for r in (1,2):
            for h in range(1,7):
                p=(h+day.month+r)%6+1
                rows.append(dict(id=len(rows)+1,race_date=day,course='ST',race_no=r,race_info='Class 4 - 1200M',horse_no=h,horse=f'HORSE {r}-{h} (K{r*100+h})',jockey=f'J{h}',trainer=f'T{h%2}',act_wt=120+h,declared_wt=1100,draw_no=h,pla=str(p),lbw=str(p-1),running_position=f'{h} {p}',finish_time=f'1:09.{p:02}',win_odds=h+2,race_class='Class 4',distance=1200,surface='TURF',track='C',going='GOOD',place_odds=2))
    return pd.DataFrame(rows)

class Tests(unittest.TestCase):
    def test_parsers(self):
        self.assertAlmostEqual(seconds('1:22.16'),82.16); self.assertEqual(lengths('10-3/4',5),10.75); self.assertEqual(lengths('---',1),0)
    def test_leakage_and_parity(self):
        h=fixture().iloc[:36].copy(); day=h.race_date.max(); prior=h[h.race_date<day]; target=h[h.race_date==day]
        original=FeatureEngine().run(h); changed=h.copy(); changed.loc[changed.race_date==day,'pla']='6'; altered=FeatureEngine().run(changed)
        cols=[c for c in original if c.startswith('f_')]; pd.testing.assert_frame_equal(original[cols],altered[cols])
        f=FeatureEngine().run(prior,target); pd.testing.assert_frame_equal(original[original.race_date==day][cols].reset_index(drop=True),f[~f._history][cols].reset_index(drop=True))
        row=f[~f._history].iloc[0]; last=prior[(prior.horse==row.horse)].iloc[-1]; self.assertAlmostEqual(row.f_last_finish,(int(last.pla)-1)/5); self.assertEqual(row.f_days_since,30)
        self.assertFalse(any('odds' in c for c in matrix(f).columns))
    def test_same_day_trainer(self):
        f=FeatureEngine().run(fixture().iloc[:12]); self.assertTrue((f.f_trainer_n==0).all())
    def test_duplicate_invalid(self):
        h=fixture().iloc[:12]; extra=h.iloc[[0]].copy(); extra['horse_no']=''; f=FeatureEngine().run(pd.concat([h,h.iloc[[0]],extra])); self.assertEqual(len(f),12)
if __name__=='__main__': unittest.main()
