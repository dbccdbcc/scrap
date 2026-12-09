"""Read-only diagnostics; never changes production probabilities or rankings."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from safe_csv_v541 import export_csv
KEY=['race_date','course_raw','race_no']
ROOT=Path(__file__).resolve().parent
DIR=ROOT/'outputs'/'prediction_diagnostics_v551'

def band(p):
    return str(pd.cut(pd.Series([p]),np.linspace(0,1,11),include_lowest=True).iloc[0])

def historical_bands(root=ROOT):
    paths=list((root/'outputs/confidence_v55').glob('*/confidence.csv'))
    if not paths: return {},''
    path=max(paths,key=lambda p:p.stat().st_mtime_ns)
    d=pd.read_csv(path); d=d[(d.scope=='first ranked')&(d.dimension=='probability')]
    z=d.groupby('band')[['n','hits']].sum()
    return {k:(int(r.n),int(r.hits)) for k,r in z.iterrows()},str(path.relative_to(root))

def make_diagnostics(out,rank_scores=None,bands=None):
    d=out[KEY+['horse_no','horse','jockey','proba_top3','rank_in_race']].copy().reset_index(drop=True)
    if d.duplicated(KEY+['horse_no']).any(): raise ValueError('Duplicate runners')
    if not d.proba_top3.between(0,1).all(): raise ValueError('Invalid probability')
    d['ranker_score']=np.nan if rank_scores is None else np.asarray(rank_scores,dtype=float)
    d['ranker_rank']=np.nan; d['race_adjusted_probability']=np.nan
    d['first_second_gap']=np.nan; d['agreement']='unknown'; d['historical_n']=np.nan; d['historical_hit_rate']=np.nan; d['probability_band']=''
    for ix in d.groupby(KEY,sort=False).indices.values():
        g=d.iloc[ix]; p=g.proba_top3.to_numpy(); target=min(3,len(g))
        if len(g)<=3: q=np.ones(len(g))
        else:
            p0=np.clip(p,1e-8,1-1e-8); logits=np.log(p0/(1-p0)); lo,hi=-50.,50.
            for _ in range(50):
                mid=(lo+hi)/2; q=1/(1+np.exp(-np.clip(logits+mid,-60,60)))
                if q.sum()>target: hi=mid
                else: lo=mid
            q=1/(1+np.exp(-np.clip(logits+(lo+hi)/2,-60,60)))
        d.loc[ix,'race_adjusted_probability']=q
        ordered=g.sort_values('rank_in_race'); first=ordered.index[0]
        if len(g)>1: d.loc[ix,'first_second_gap']=ordered.proba_top3.iloc[0]-ordered.proba_top3.iloc[1]
        if np.isfinite(g.ranker_score).all():
            order=g.sort_values(['ranker_score','horse_no'],ascending=[False,True]).index
            d.loc[order,'ranker_rank']=np.arange(1,len(g)+1); d.loc[ix,'agreement']='agree' if order[0]==first else 'disagree'
        b=band(d.loc[first,'proba_top3']); d.loc[first,'probability_band']=b
        if b in (bands or {}):
            n,h=bands[b]; d.loc[first,'historical_n']=n; d.loc[first,'historical_hit_rate']=h/n if n else np.nan
    return d

def save_diagnostics(d,run,stamp,model_id,ranker_id,source,archived):
    DIR.mkdir(parents=True,exist_ok=True); d=d.copy()
    for k,v in [('prediction_run_id',run),('predicted_at_utc',stamp.isoformat()),('model_id',model_id),('ranker_id',ranker_id),('historical_source',source),('db_archived',archived)]: d[k]=v
    path=DIR/(run+'.csv')
    if path.exists(): raise FileExistsError(path)
    return export_csv(d,path)

def matched_outcomes(d,archive,evaluation):
    k=KEY+['prediction_run_id']; h=k+['horse_no']; d=d.copy(); archive=archive.copy(); evaluation=evaluation.copy()
    for f in (d,archive,evaluation): f['race_date']=pd.to_datetime(f.race_date).dt.strftime('%Y-%m-%d')
    e=evaluation[evaluation.status=='Evaluated'][k]
    if e.duplicated(KEY).any(): raise ValueError('Multiple eligible runs')
    a=archive.merge(e,on=k,validate='many_to_one')
    return d.merge(a[h+['actual_position','actual_top3']],on=h,validate='one_to_one')

def compare_saved(root=ROOT):
    folder=root/'outputs/live_history'
    def latest(pattern):
        paths=list(folder.glob(pattern))
        if not paths: raise FileNotFoundError('Evaluate completed races first: '+pattern)
        return max(paths,key=lambda p:p.stat().st_mtime_ns)
    a=pd.read_csv(latest('prediction_archive*.csv')); e=pd.read_csv(latest('race_evaluation*.csv'))
    paths=list((root/'outputs/prediction_diagnostics_v551').glob('*.csv'))
    if not paths: print('No diagnostic snapshots yet.'); return
    d=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    m=matched_outcomes(d,a,e)
    target=root/'outputs/prediction_diagnostics_v551_reports'; target.mkdir(parents=True,exist_ok=True)
    export_csv(m,target/'matched_diagnostics.csv')
    t=m[(m.rank_in_race==1)&m.actual_top3.notna()]; rows=[]
    for label,g in t.groupby('agreement'):
        rows.append({'agreement':label,'n':len(g),'hits':int(g.actual_top3.sum()),'hit_rate':g.actual_top3.mean()})
    export_csv(pd.DataFrame(rows,columns=['agreement','n','hits','hit_rate']),target/'live_agreement.csv')
    print(f'Matched {len(m)} archived runners; {len(t)} original first picks with known outcomes. Withdrawals excluded from hit-rate denominator. Reports: {target}')
    if rows: print(pd.DataFrame(rows).to_string(index=False))
    else: print('No eligible diagnostic outcomes yet; older predictions are not backfilled.')

if __name__=='__main__': compare_saved()
