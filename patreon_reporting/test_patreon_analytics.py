import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from test_patreon_data_audit import fixture
from patreon_data_audit import audit
from patreon_analytics import calculate, market_baseline, make_charts, bootstrap

class AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d=fixture(); older=d.copy(); older.race_date-=pd.Timedelta(days=100)
        cls.raw=pd.concat([older,d],ignore_index=True)
        cls.s,cls.r,cls.c,cls.g,cls.h,cls.w=audit(cls.raw,'2026-02-01',return_context=True)
        cls.stats,cls.meta=calculate(cls.h,cls.w,200)
    def test_window_and_total(self):
        self.assertEqual(len(self.w),2000);self.assertEqual(self.w.top3.sum(),600)
        f=self.stats[self.stats.analysis.eq('market')];self.assertEqual(f.starts.sum(),2000);self.assertEqual(f.top3.sum(),600)
    def test_reference(self):
        f=self.stats[self.stats.analysis.eq('market')];self.assertTrue(np.allclose(f.random_baseline_pct,30)); self.assertEqual(self.meta['coverage_pct'],100)
    def test_no_current_outcome_leak(self):
        a,_=market_baseline(self.h,self.w);h=self.h.copy();w=self.w.copy();h.loc[h.race_date.ge(w.race_date.min()),'top3']=0;w['top3']=0
        b,_=market_baseline(h,w);np.testing.assert_allclose(a.market_expected,b.market_expected)
    def test_group_counts(self):
        a=self.g[(self.g.gate=='READY') & self.g.analysis.isin(self.stats.analysis.unique())];self.assertEqual(len(a),len(self.stats))
        m=a.merge(self.stats,on=['analysis','group']);self.assertEqual(len(m),len(a));self.assertTrue(m.starts_x.eq(m.starts_y).all())
    def test_dead_heat_and_nonfinish(self):
        d=fixture();d.loc[d.index[-7],'pla']='3 DH';d.loc[d.index[-1],'pla']='DNF';s,r,c,g,h,w=audit(d,'2026-02-01',return_context=True);stats,_=calculate(h,w,200)
        self.assertEqual(w.top3.sum(),601);self.assertEqual(len(w),2000);self.assertEqual(stats[stats.analysis.eq('market')].top3.sum(),601)
    def test_missing_reference(self):
        x,m=market_baseline(self.w,self.w);self.assertEqual(m['coverage_pct'],0);self.assertTrue(x.market_expected.isna().all())
    def test_bootstrap_reproducible(self):
        w=self.w.assign(field_baseline=.3);a=bootstrap(w,np.random.default_rng(1),200);b=bootstrap(w,np.random.default_rng(1),200);self.assertEqual(a,b)
    def test_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            names=make_charts(self.stats,Path(tmp),self.s);self.assertGreater(len(names),0);self.assertTrue(all((Path(tmp)/n).stat().st_size>1000 for n in names))

class UpgradeTests(unittest.TestCase):
    def test_fallback_and_unsupported(self):
        h=pd.DataFrame({'race_date':pd.date_range('2025-01-01',periods=120),'race_id':range(120),'field_size':10,'market_group':'1','top3':[1,0]*60})
        w=pd.DataFrame({'race_date':pd.to_datetime(['2026-01-01']*3),'race_id':[120,121,122],'field_size':[10,14,14],'market_group':['1','1','2'],'top3':[0,0,1]})
        x,m=market_baseline(h,w)
        self.assertEqual(x.market_reference_level.tolist(),['rank_field','rank_only','unsupported']);self.assertEqual(x.market_expected.iloc[1],.5);self.assertTrue(pd.isna(x.market_expected.iloc[2]));self.assertEqual(m['reference_levels']['rank_only'],1)
    def test_paired_market_interval(self):
        from patreon_analytics import market_interval
        f=pd.DataFrame({'race_id':[1,2,3],'top3':[1,1,1],'market_expected':[.5,.5,.5]});self.assertEqual(market_interval(f,np.random.default_rng(1),200),(50.,50.,200.,200.))
    def test_label(self):
        from patreon_charts import unpack,label
        self.assertEqual(label(unpack('prior_margin_band=Lost <=1 length')['prior_margin_band']),'Lost by ≤1 length')
    def test_surprise(self):
        from patreon_analytics import surprise
        w=pd.DataFrame([dict(race_id=r,course='ST',surface='TURF',distance=1200,field_size=4,market_rank=i,top3=int(i<=3)) for r in range(25) for i in range(1,5)])
        f=surprise(w,200);self.assertAlmostEqual(f.loc[f.group.eq('All'),'surprise_index'].iloc[0],100/3);self.assertEqual(len(f),3)
    def test_insights_json(self):
        from patreon_analytics import surprise
        from patreon_insights import make_insights
        import json
        with tempfile.TemporaryDirectory() as tmp:
            make_insights(AnalyticsTests.stats,AnalyticsTests.s,Path(tmp),surprise(AnalyticsTests.w,200));d=json.loads((Path(tmp)/'insights.json').read_text());self.assertEqual(d['status'],'INTERNAL_DRAFT_ONLY');self.assertEqual(len(d['topics']),5)
if __name__=='__main__':unittest.main()
