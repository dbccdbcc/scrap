"""Research only: chronological place models. Never writes production files or DB."""
import argparse, json
from collections import defaultdict, deque
from datetime import datetime
import numpy as np
import pandas as pd
from feature_engine_v5 import FeatureEngine, KEY, prepare, conditions, horse_code, lengths, norm, num, class_num, matrix
from model_common_v5 import history, database, OUT, metrics
from train_model_v5 import classifier, subset
from research_v52 import race_calibrate
from research_v53 import summarize, pack


def enhanced(raw):
    """All ratings and form state are frozen until the whole date ends."""
    h=prepare(raw,True); ratings=defaultdict(lambda:1500.); past=defaultdict(lambda:deque(maxlen=12)); rows=[]
    for day, meeting in h.groupby('race_date',sort=True):
        pending=[]; changes=defaultdict(float)
        for key,g in meeting.groupby(KEY,sort=False):
            rs=g.to_dict('records'); ids=[r['horse_code'] or 'NAME:'+r['horse_name'] for r in rs]; n=len(rs)
            if n<2: continue
            er=np.array([ratings[i] for i in ids]); pos=np.array([r['position'] for r in rs]); pos=np.where(np.isfinite(pos),pos,n+1)
            for k,(r,i) in enumerate(zip(rs,ids)):
                c,d,s,t,going=conditions(r); cl=class_num(c); hist=list(past[i]); opp=np.delete(er,k)
                def mean(col,w=5,sd=False):
                    v=np.array([x[col] for x in hist[-w:]],float); v=v[np.isfinite(v)]; return float(np.std(v) if sd else np.mean(v)) if len(v) else np.nan
                f=dict(id=r['id'], f_v6_elo=er[k], f_v6_elo_relative=er[k]-opp.mean(),f_v6_opposition_mean5=mean(0),f_v6_elo_residual5=mean(1),f_v6_margin_mean3=mean(2,3),f_v6_margin_mean5=mean(2),f_v6_margin_std5=mean(2,sd=True),f_v6_finish_std5=mean(3,sd=True),f_v6_close_mean5=mean(4),f_v6_mid_gain5=mean(5),f_v6_pace_std5=mean(6,sd=True),f_v6_class_mean5=mean(7),f_v6_weight_mean5=mean(8),f_v6_draw_style=num(r.get('draw_no'))/n*mean(6),f_v6_distance_delta=abs(d-mean(9)),f_v6_weight_delta=num(r.get('act_wt'))-mean(8),f_v6_class_delta=cl-mean(7))
                rows.append(f)
                expected=1/(1+10**np.clip((opp-er[k])/400,-8,8)); other=np.delete(pos,k); actual=(pos[k]<other)+.5*(pos[k]==other); residual=float(np.mean(actual-expected)); changes[i]+=24*residual
                tokens=norm(r.get('running_position')).split(); p=[int(x) for x in tokens] if len(tokens)>=2 and all(x.isdigit() and 1<=int(x)<=n for x in tokens) else []
                early=(p[0]-1)/(n-1) if p else np.nan; close=(p[-2]-p[-1])/(n-1) if p else np.nan; mid=(p[0]-p[len(p)//2])/(n-1) if len(p)>=3 else np.nan
                pending.append((i,(opp.mean(),residual,lengths(r.get('lbw'),r['position']),min(1,(pos[k]-1)/(n-1)),close,mid,early,cl,num(r.get('act_wt')),d)))
        for i,delta in changes.items(): ratings[i]+=delta
        for i,v in pending: past[i].append(v)
    return pd.DataFrame(rows)


def build(raw):
    z=FeatureEngine().run(raw,progress=True); e=enhanced(raw); z=z.merge(e,on='id',how='left',validate='one_to_one'); z=z.sort_values(KEY+['horse_no']).reset_index(drop=True)
    g=z.groupby(KEY); return z[(g.top3.transform('sum')>=3)&(g.win.transform('sum')>=1)&(g.id.transform('size')>=3)].copy()


def evaluate(z,a):
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    x=matrix(z); old=[c for c in x if not c.startswith('f_v6_')]; new=list(x.columns); pp=[]; folds=[]
    start,end=map(pd.Timestamp,(a.validation_start,a.test_start)); d=start
    while d<end:
        nxt=min(d+pd.DateOffset(months=3),end); tr=subset(z,d,a.years); va=z[(z.race_date>=d)&(z.race_date<nxt)]
        if va.empty: d=nxt; continue
        if tr.top3.nunique()!=2: raise ValueError(f'Insufficient training before {d}')
        def fit(m,cols):
            m.fit(x.loc[tr.index,cols],tr.top3.astype(int)); return m.predict_proba(x.loc[va.index,cols])[:,1]
        def xgb(): return classifier(a.trees).set_params(n_jobs=a.threads)
        scores={'baseline':fit(xgb(),old),'v6_xgb':fit(xgb(),new)}
        scores['v6_lgbm']=fit(LGBMClassifier(n_estimators=a.trees,learning_rate=.04,num_leaves=31,max_depth=5,min_child_samples=20,reg_lambda=5,n_jobs=a.threads,verbosity=-1,random_state=42),new)
        scores['v6_catboost']=fit(CatBoostClassifier(iterations=a.trees,depth=5,learning_rate=.04,l2_leaf_reg=5,thread_count=a.threads,verbose=False,random_seed=42,allow_writing_files=False),new)
        scores['v6_ensemble']=np.mean([scores[k] for k in ('v6_xgb','v6_lgbm','v6_catboost')],axis=0)
        scores['v6_ensemble_adjusted']=race_calibrate(va,scores['v6_ensemble']); scores['baseline_adjusted']=race_calibrate(va,scores['baseline'])
        for name,p in scores.items():
            folds.append(dict(experiment=name,fold=str(d.date()),**metrics(va,p,p))); q=pack(va,name,p,p); q['win_odds']=va.win_odds.to_numpy(); pp.append(q)
        print(f'V6 fold {d.date()} complete ({len(va)} runners)',flush=True); d=nxt
    if not pp: raise ValueError('No validation races')
    return pd.concat(pp,ignore_index=True),pd.DataFrame(folds)


def market_groups(pp):
    q=pp.copy(); q['odds']=pd.to_numeric(q.win_odds,errors='coerce'); good=q.odds.gt(0).groupby([q.experiment]+[q[k] for k in KEY]).transform('all'); q=q[good].copy(); q['market_rank']=q.groupby(['experiment']+KEY).odds.rank(method='min'); q['band']=pd.cut(q.market_rank,[0,1,2,4,7,np.inf],labels=['1','2','3-4','5-7','8+']); q['sq']=(q.probability-q.top3)**2
    return q.groupby(['experiment','band'],observed=True).agg(runners=('top3','size'),actual_place_rate=('top3','mean'),mean_probability=('probability','mean'),brier=('sq','mean')).reset_index()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--years',type=int,default=5); p.add_argument('--trees',type=int,default=350); p.add_argument('--threads',type=int,default=12); p.add_argument('--validation-start',default='2024-01-01'); p.add_argument('--test-start',default='2026-01-01'); p.add_argument('--csv'); a=p.parse_args()
    start,end=map(pd.Timestamp,(a.validation_start,a.test_start)); assert start<end and min(a.trees,a.threads)>0 and a.years>=0
    raw=pd.read_csv(a.csv) if a.csv else history(database()); raw=raw[pd.to_datetime(raw.race_date)<end].copy(); z=build(raw); pp,folds=evaluate(z,a); summary,breakdown,intervals=summarize(pp)
    out=OUT.parent/'v6_research'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    for name,frame in [('summary',summary),('folds',folds),('race_breakdown',breakdown),('paired_intervals',intervals),('validation_predictions',pp),('market_groups',market_groups(pp))]: frame.to_csv(out/f'{name}.csv',index=False)
    # Compare market rankings on the same subset with complete positive final odds.
    market=[]
    for name,q in pp.groupby('experiment'):
        odds=pd.to_numeric(q.win_odds,errors='coerce'); valid=odds.gt(0).groupby([q[k] for k in KEY]).transform('all'); v=q[valid]
        if len(v): market.append(dict(experiment=name,**metrics(v,v.score.to_numpy(),v.probability.to_numpy()))); market.append(dict(experiment=name+'_market_reference',**metrics(v,-odds[valid].to_numpy())))
    pd.DataFrame(market).to_csv(out/'market_comparison.csv',index=False)
    (out/'settings.json').write_text(json.dumps(vars(a),indent=2)); print(summary.to_string(index=False),flush=True); print('V6 research saved:',out,flush=True)
if __name__=='__main__': main()
