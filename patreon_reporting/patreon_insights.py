"""Fixed-topic descriptive insights, no cherry-picking or betting recommendations."""
import json
import pandas as pd

def make_insights(stats,s,out,sp):
    records=[]
    for analysis,groups in [('prior_margin',['prior_margin_band=Lost <=1 length','prior_margin_band=Won','prior_margin_band=Lost >1 length']),('market',['market_group=1']),('rest',['rest_band=15-28','rest_band=121+']),('draw_course_distance',None),('style_distance',None)]:
        f=stats[stats.analysis.eq(analysis)]
        if groups is not None:f=f[f.group.isin(groups)]
        cols=['group','starts','races','top3','rate_pct','ci_low_pct','ci_high_pct','market_expected_rate_pct','market_difference_pp','market_difference_low_pp','market_difference_high_pp','market_fallback_starts']
        rows=json.loads(f[cols].to_json(orient='records'))
        for r in rows:
            if analysis=='market':r['miss_rate_pct']=100-r['rate_pct'];r['miss_count']=r['starts']-r['top3']
        records.append({'topic':analysis,'groups':rows})
    obj={'status':'INTERNAL_DRAFT_ONLY','window':{'first_date':s['first_date'],'last_date':s['last_date'],'races':s['eligible_races'],'starts':s['starter_rows']},'notes':['Fixed topics; no significance or causal claims.','Observed early position and final odds are retrospective.','Market intervals conditional on fitted reference.','Official completeness and publication rights unverified.'],'topics':records,'surprise':json.loads(sp.to_json(orient='records'))}
    (out/'insights.json').write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
