"""Read-only confidence diagnostics for archived V5.3 validation and V5.4.1 live reports."""
import argparse
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

KEY=['race_date','course','race_no']
BASE=Path(__file__).resolve().parent

def load_validation(path):
    d=pd.read_csv(path); b=d[d.experiment=='baseline'].copy(); r=d[d.experiment=='ranker'].copy()
    k=KEY+['horse_no']
    if b.empty or b.duplicated(k).any() or r.duplicated(k).any(): raise ValueError('Missing baseline or duplicate runners')
    if not b.probability.between(0,1).all() or not b.top3.isin([0,1]).all(): raise ValueError('Invalid probabilities or outcomes')
    b=b.sort_values(KEY+['score','horse_no'],ascending=[True,True,True,False,True]); b['rank']=b.groupby(KEY).cumcount()+1
    r=r.sort_values(KEY+['score','horse_no'],ascending=[True,True,True,False,True]); r['ranker_rank']=r.groupby(KEY).cumcount()+1
    b=b.merge(r[k+['ranker_rank']],on=k,how='left',validate='one_to_one')
    b['date']=pd.to_datetime(b.race_date); b['period']=b.date.dt.year.astype(str)
    return b

def stats(g):
    p=g.probability; y=g.top3
    return dict(n=len(g),hits=int(y.sum()),hit_rate=y.mean(),mean_probability=p.mean(),brier=((p-y)**2).mean(),calibration_gap=y.mean()-p.mean())

def diagnostic(b):
    rows=[]
    def add(d,scope,dimension,col):
        for (period,val),g in d.groupby(['period',col],observed=True,dropna=False):
            rows.append(dict(period=period,scope=scope,dimension=dimension,band=str(val),**stats(g)))
    b=b.copy(); b['probability_band']=pd.cut(b.probability,np.linspace(0,1,11),include_lowest=True)
    add(b,'all runners','probability','probability_band')
    t=b[b['rank']==1].copy(); second=b[b['rank']==2][KEY+['probability']].rename(columns={'probability':'second_probability'})
    t=t.merge(second,on=KEY,how='left',validate='one_to_one'); t['gap']=t.probability-t.second_probability
    t['gap_band']=pd.cut(t.gap,[-np.inf,.025,.05,.10,.20,np.inf]); t['agreement']=np.where(t.ranker_rank.isna(),'unknown',np.where(t.ranker_rank==1,'agree','disagree'))
    for dimension,col in [('probability','probability_band'),('gap','gap_band'),('agreement','agreement'),('course','course'),('surface','f_surface'),('distance','f_distance'),('class','f_class_number')]: add(t,'first ranked',dimension,col)
    t['overall']='all'; add(t,'first ranked','overall','overall')
    return pd.DataFrame(rows)

def live_report(archive,report):
    a=pd.read_csv(archive); r=pd.read_csv(report); k=['race_date','course_raw','race_no','prediction_run_id']; r=r[r.status=='Evaluated']
    if r.duplicated(k[:3]).any(): raise ValueError('Multiple eligible runs per race')
    a=a.merge(r[k+['starters']],on=k,validate='many_to_one'); rows=[]
    for key,g in a.groupby(k):
        g=g.sort_values('rank_in_race'); matched=g[g.actual_top3.notna()]; missing=g[g.actual_top3.isna()]
        if len(matched)!=int(g.starters.iloc[0]): raise ValueError('Starter count mismatch')
        # Missing outcomes are not automatically interpreted as withdrawals.
        for scope,z in [('original first pick',g.head(1)),('starter-adjusted first pick',matched.head(1)),('starter-adjusted top 3',matched.head(3))]:
            settled=z[z.actual_top3.notna()]; rows.append(dict(zip(k,key),scope=scope,missing_outcomes=len(missing),selections=len(z),known=len(settled),hits=int(settled.actual_top3.sum()),hit_rate=settled.actual_top3.mean()))
    return pd.DataFrame(rows)

def paper_summary(path):
    """Descriptive settlement accounting for manually supplied, pre-recorded paper selections."""
    d=pd.read_csv(path)
    cols=['selection_id','settled_at','stake','gross_return','settlement_source','status']
    if not set(cols).issubset(d): raise ValueError('Missing paper ledger columns')
    if d.selection_id.isna().any() or d.selection_id.duplicated().any(): raise ValueError('Duplicate or missing selection ID')
    if not d.status.isin(['settled','void','pending']).all(): raise ValueError('Unknown status')
    d=d[d.status.isin(['settled','void'])].copy()
    if d.empty: return d,dict(settled=0)
    d['settled_at']=pd.to_datetime(d.settled_at,utc=True,errors='raise')
    if d.settled_at.isna().any() or d.settlement_source.fillna('').str.strip().eq('').any(): raise ValueError('Missing settlement evidence')
    for c in ['stake','gross_return']: d[c]=pd.to_numeric(d[c],errors='raise')
    if not np.isfinite(d[['stake','gross_return']]).all().all() or (d.stake<=0).any() or (d.gross_return<0).any(): raise ValueError('Invalid amounts')
    if not np.allclose(d.loc[d.status=='void','stake'],d.loc[d.status=='void','gross_return']): raise ValueError('Void must return stake')
    d=d.sort_values(['settled_at','selection_id']); d['net']=d.gross_return-d.stake; d['cumulative_net']=d.net.cumsum()
    d['drawdown']=d.cumulative_net.cummax().clip(lower=0)-d.cumulative_net
    risk=d.loc[d.status=='settled','stake'].sum()
    return d,dict(settled=int((d.status=='settled').sum()),void=int((d.status=='void').sum()),settled_stake=float(risk),net=float(d.net.sum()),roi=float(d.net.sum()/risk) if risk else None,max_drawdown=float(d.drawdown.max()))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--validation',type=Path); p.add_argument('--archive',type=Path); p.add_argument('--evaluation',type=Path); p.add_argument('--out',type=Path); p.add_argument('--paper-ledger',type=Path); a=p.parse_args()
    if a.validation is None:
        candidates=list((BASE/'outputs/v53_research').glob('*/validation_predictions.csv'))
        if not candidates: p.error('Run V5.3 research first or supply --validation')
        a.validation=max(candidates,key=lambda x:x.stat().st_mtime)
    out=a.out or BASE/'outputs/confidence_v55'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out.mkdir(parents=True,exist_ok=True)
    b=load_validation(a.validation); d=diagnostic(b); d.to_csv(out/'confidence.csv',index=False)
    print('Validation source:',a.validation); print('Historical diagnostics (exploratory; both years previously used for research):'); print(d[(d.scope=='first ranked') & d.dimension.isin(['overall','probability','agreement'])].to_string(index=False))
    archive=a.archive or BASE/'outputs/live_history/prediction_archive.csv'; report=a.evaluation or BASE/'outputs/live_history/race_evaluation.csv'
    if archive.exists() and report.exists():
        l=live_report(archive,report); l.to_csv(out/'live_confidence.csv',index=False); print('Live evaluation:',l.groupby('scope')[['known','hits']].sum().to_string() if len(l) else 'No eligible races')
    ledger=a.paper_ledger or BASE/'outputs/paper_ledger.csv'
    if ledger.exists():
        import json
        settled,summary=paper_summary(ledger); settled.to_csv(out/'paper_settlements.csv',index=False); (out/'paper_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print('Manual paper ledger (source not independently verified):',summary)
    else: print('Financial returns unavailable: no verified settlement dividends in these inputs.')
    print('Reports:',out)
if __name__=='__main__': main()
