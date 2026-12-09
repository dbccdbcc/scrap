import unittest
import pandas as pd
from patreon_data_audit import audit, COLS

def fixture():
    rows=[]
    for day in pd.date_range('2026-01-01',periods=22):
        for race in range(1,11):
            for i in range(1,11):
                rows.append(dict(race_date=day,course='ST',race_no=race,horse_no=i,horse=f'HORSE {race}-{i} (H{race*10+i})',pla=str(i),race_info='Class 4 1200M',race_class='Class 4',distance=1200,surface='TURF',track='A',going='GOOD',jockey=f'J{i}',trainer=f'T{i}',act_wt=120,declared_wt=1100,draw_no=i,lbw='-' if i==1 else str(i-1),running_position=f'{i} {i} {i}',finish_time='1:10.23',win_odds=i+1))
    return pd.DataFrame(rows,columns=COLS)

class AuditTests(unittest.TestCase):
    def test_window(self):
        s,r,c,g=audit(fixture(),'2026-02-01')
        self.assertEqual(s['eligible_races'],200); self.assertEqual(s['starter_rows'],2000); self.assertEqual(s['structural_gate'],'PASS')
        self.assertEqual(s['first_date'],'2026-01-03'); self.assertEqual(c.set_index('field').loc['rest_days','valid'],2000)
        self.assertEqual(g.loc[(g.analysis=='market') & (g.group=='market_group=1'),'starts'].iloc[0],200)
    def test_invalid(self):
        d=fixture(); d.loc[d.index[-1],'pla']='UNKNOWN'; s,*_=audit(d,'2026-02-01'); self.assertEqual(s['eligible_races'],199); self.assertEqual(s['structural_gate'],'FAIL')
    def test_duplicate(self):
        d=fixture(); d=pd.concat([d,d.tail(1)],ignore_index=True); s,*_=audit(d,'2026-02-01'); self.assertEqual(s['eligible_races'],199)
    def test_scratch_nonfinish_dead_heat(self):
        d=fixture(); d.loc[d.index[-1],'pla']='WV'; d.loc[d.index[-2],'pla']='DNF'; d.loc[d.index[-7],'pla']='3 DH'; s,r,*_=audit(d,'2026-02-01'); self.assertEqual(s['eligible_races'],200); self.assertEqual(s['starter_rows'],1999); self.assertEqual(r.iloc[-1].top3,4)
    def test_blank_scratch_and_reused_number(self):
        d=fixture(); extra=d.tail(2).copy(); extra['pla']='WV'; extra['horse']=['SCRATCH A (X1)','SCRATCH B (X2)']; extra['horse_no']=[None,10]
        d=pd.concat([d,extra],ignore_index=True); s,r,*_=audit(d,'2026-02-01')
        self.assertEqual(s['eligible_races'],200); self.assertEqual(s['starter_rows'],2000)
        self.assertEqual(r.iloc[-1].scratch_invalid_horse,1); self.assertEqual(r.iloc[-1].withdrawals,2)
    def test_blank_starter_still_fails(self):
        d=fixture(); d.loc[d.index[-1],'horse_no']=None; s,*_=audit(d,'2026-02-01'); self.assertEqual(s['eligible_races'],199)
    def test_verified_cancelled_gap(self):
        d=fixture(); d['race_date']+=pd.Timedelta(days=(pd.Timestamp('2026-11-14')-pd.Timestamp('2026-01-22')).days)
        d=d[~(d.race_date.eq(pd.Timestamp('2026-11-14')) & d.race_no.eq(6))]
        s,*_=audit(d,'2026-11-15'); self.assertEqual(s['structural_gate'],'PASS'); self.assertEqual(len(s['confirmed_cancelled_races']),1)
        d=d[~(d.race_date.eq(pd.Timestamp('2026-11-14')) & d.race_no.eq(7))]
        s,*_=audit(d,'2026-11-15'); self.assertEqual(s['structural_gate'],'FAIL'); self.assertEqual(s['visible_race_number_gaps'][0]['missing_race_numbers'],[7])
    def test_no_data(self):
        s,*_=audit(fixture(),'2025-01-01'); self.assertEqual(s['structural_gate'],'FAIL')
    def test_cutoff(self):
        s,*_=audit(fixture(),'2026-01-21'); self.assertEqual(s['last_date'],'2026-01-20'); self.assertEqual(s['eligible_races'],200)

if __name__=='__main__': unittest.main()
