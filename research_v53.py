"""Research-only walk-forward comparisons. No production model/database writes."""
import argparse,json
from datetime import datetime
import numpy as np
import pandas as pd
from xgboost import XGBRanker
from feature_engine_v5 import FeatureEngine,matrix,KEY
from model_common_v5 import database,history,metrics,OUT
from train_model_v5 import classifier,subset
from research_v52 import race_calibrate


def evaluate(z,a):
    x=matrix(z); start,end=map(pd.Timestamp,(a.validation_start,a.test_start)); d=start
    predictions=[]; folds=[]
    while d<end:
        nxt=min(d+pd.DateOffset(months=3),end); tr=subset(z,d,a.years); va=z[(z.race_date>=d)&(z.race_date<nxt)]
        if va.empty: d=nxt; continue
        if tr.top3.nunique()<2: raise ValueError(f'Insufficient training data before {d}')
        def fit(t,v,weights=None):
            m=classifier(a.trees); m.set_params(n_jobs=a.threads); m.fit(x.loc[t.index],t.top3.astype(int),sample_weight=weights)
            return m.predict_proba(x.loc[v.index])[:,1]
        base=fit(tr,va); scores={'baseline':base,'race_calibrated':race_calibrate(va,base)}
        for half in (365,730):
            w=np.exp2(-(d-tr.race_date).dt.days.to_numpy()/half); w/=w.mean()
            scores[f'recency_{half}d']=fit(tr,va,w)
        course=base.copy()
        for c,ix in va.groupby('course',sort=False).indices.items():
            t=tr[tr.course==c]
            if len(t)>=500 and t.top3.nunique()==2: course[ix]=fit(t,va.iloc[ix])
            else: print(f'Course {c}: pooled fallback',flush=True)
        scores['course_specific']=course; scores['course_blend']=.5*base+.5*course
        rank=XGBRanker(n_estimators=a.trees,max_depth=5,learning_rate=.04,tree_method='hist',n_jobs=a.threads,random_state=42,objective='rank:ndcg',eval_metric='ndcg@3')
        rank.fit(x.loc[tr.index],tr.relevance.astype(int),group=tr.groupby(KEY,sort=False).size().to_numpy())
        rp=rank.predict(x.loc[va.index]); q=va[KEY].copy(); q['rank_score']=rp; q['base']=base
        # Blend within-race percentile ranks, not incomparable raw scores or probabilities.
        r=q.groupby(KEY).rank_score.rank(pct=True).to_numpy(); b=q.groupby(KEY).base.rank(pct=True).to_numpy()
        for name,p in scores.items():
            folds.append(dict(experiment=name,fold=str(d.date()),**metrics(va,p,p)))
            predictions.append(pack(va,name,p,p))
        for name,s in [('ranker',rp),('ensemble_25',.75*b+.25*r),('ensemble_50',.5*b+.5*r)]:
            folds.append(dict(experiment=name,fold=str(d.date()),**metrics(va,s)))
            predictions.append(pack(va,name,s,None))
        print(f'Completed fold {d.date()} ({len(va)} runners)',flush=True); d=nxt
    if not predictions: raise ValueError('No validation races')
    return pd.concat(predictions,ignore_index=True),pd.DataFrame(folds)


def pack(v,name,score,prob):
    q=v[KEY+['horse_no','horse','jockey','top3','win','relevance','f_surface','f_distance','f_class_number']].copy(); q['experiment']=name; q['score']=score; q['probability']=np.nan if prob is None else prob; return q


def summarize(pp):
    summary=[]; breakdown=[]; race_rows=[]
    def calc(q): return metrics(q,q.score.to_numpy(),None if q.probability.isna().all() else q.probability.to_numpy())
    for name,q in pp.groupby('experiment',sort=False):
        summary.append(dict(experiment=name,**calc(q)))
        for col in ('course','f_surface','f_distance','f_class_number'):
            labels=q.groupby(KEY)[col].transform('first')
            for label in labels.drop_duplicates():
                mask=labels.isna() if pd.isna(label) else labels.eq(label)
                breakdown.append(dict(experiment=name,dimension=col,category=str(label),**calc(q[mask])))
        for key,g in q.groupby(KEY,sort=False):
            pick=g.sort_values(['score','horse_no'],ascending=[False,True]).head(3)
            race_rows.append(dict(zip(KEY,key),experiment=name,precision=pick.top3.sum()/3))
    # Paired bootstrap by meeting date, retaining within-date dependence.
    r=pd.DataFrame(race_rows); wide=r.pivot(index=KEY,columns='experiment',values='precision'); rng=np.random.default_rng(42); intervals=[]
    for name in wide:
        delta=(wide[name]-wide.baseline).dropna(); by=delta.groupby(level='race_date').agg(['sum','count']); n=len(by); ix=rng.integers(0,n,(2000,n)); vals=by['sum'].to_numpy()[ix].sum(axis=1)/by['count'].to_numpy()[ix].sum(axis=1)
        intervals.append(dict(experiment=name,delta_precision=delta.mean(),ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),paired_races=len(delta)))
    return pd.DataFrame(summary),pd.DataFrame(breakdown),pd.DataFrame(intervals)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--years',type=int,default=5); p.add_argument('--trees',type=int,default=350); p.add_argument('--threads',type=int,default=12); p.add_argument('--validation-start',default='2024-01-01'); p.add_argument('--test-start',default='2026-01-01'); p.add_argument('--csv'); a=p.parse_args()
    start,end=map(pd.Timestamp,(a.validation_start,a.test_start))
    if start>=end or min(a.trees,a.threads)<1 or a.years<0: raise ValueError('Invalid settings')
    raw=pd.read_csv(a.csv) if a.csv else history(database()); raw=raw[pd.to_datetime(raw.race_date)<end]
    z=FeatureEngine().run(raw,progress=True).sort_values(KEY+['horse_no']).reset_index(drop=True); g=z.groupby(KEY); z=z[(g.top3.transform('sum')>=3)&(g.win.transform('sum')>=1)&(g.id.transform('size')>=3)].copy()
    pp,folds=evaluate(z,a); summary,breakdown,intervals=summarize(pp)
    out=OUT.parent/'v53_research'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    for name,frame in [('summary',summary),('folds',folds),('race_breakdown',breakdown),('paired_intervals',intervals),('validation_predictions',pp)]: frame.to_csv(out/f'{name}.csv',index=False)
    (out/'settings.json').write_text(json.dumps(vars(a),indent=2)); print(summary.to_string(index=False),flush=True); print('Research complete:',out,flush=True)
if __name__=='__main__': main()
