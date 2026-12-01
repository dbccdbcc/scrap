"""Research only. No production model or database writes."""
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque
import json
import numpy as np
import pandas as pd
from feature_engine_v5 import FeatureEngine, matrix, KEY
from model_common_v5 import database, history, metrics, OUT
from train_model_v5 import classifier, subset


def groups(cols):
    return {'all':cols, 'no_jockey_trainer':[c for c in cols if not c.startswith('f_jockey_trainer_')],
            'no_jockey':[c for c in cols if 'jockey' not in c],
            'no_draw_history':[c for c in cols if c not in ('f_draw_n','f_draw_win','f_draw_top3')],
            'no_draw':[c for c in cols if not (c=='f_draw' or c.startswith('f_draw_'))],
            'no_trainer':[c for c in cols if 'trainer' not in c],
            'no_h2h':[c for c in cols if not c.startswith('f_h2h_')],
            'horse_only':[c for c in cols if 'jockey' not in c and 'trainer' not in c],
            'adjusted_jockey':[c for c in cols if 'jockey' not in c]+['adj_jockey','adj_jockey_course','adj_jockey_n']}


def race_calibrate(frame,p):
    """Shift logits per race to sum to three; preserves within-race ordering."""
    p=np.asarray(p,dtype=float); result=p.copy()
    for ix in frame.groupby(KEY,sort=False).indices.values():
        if len(ix)<=3: result[ix]=1.; continue
        q=np.clip(p[ix],1e-8,1-1e-8); logits=np.log(q/(1-q)); lo,hi=-50.,50.
        for _ in range(40):
            mid=(lo+hi)/2; s=(1/(1+np.exp(-np.clip(logits+mid,-60,60)))).sum()
            if s>3: hi=mid
            else: lo=mid
        result[ix]=1/(1+np.exp(-np.clip(logits+(lo+hi)/2,-60,60)))
    return result


def adjusted_features(z,x,years,trees,threads):
    # Quarterly OOF horse-only predictions, starting after one year of warmup.
    # No current-quarter target enters the model; residuals enter state only after their date.
    horse=[c for c in x if 'jockey' not in c and 'trainer' not in c]
    d=z.race_date.min().normalize()+pd.DateOffset(years=1)
    expected=pd.Series(np.nan,index=z.index)
    while d<=z.race_date.max():
        nxt=d+pd.DateOffset(months=3); tr=subset(z,d,years); va=z[(z.race_date>=d)&(z.race_date<nxt)]
        if len(va) and tr.top3.nunique()==2:
            m=classifier(trees); m.set_params(n_jobs=threads); m.fit(x.loc[tr.index,horse],tr.top3.astype(int))
            expected.loc[va.index]=m.predict_proba(x.loc[va.index,horse])[:,1]
        print('Horse-only OOF:',d.date(),flush=True); d=nxt
    state=defaultdict(lambda:deque(maxlen=200)); out=pd.DataFrame(index=z.index,columns=['adj_jockey','adj_jockey_course','adj_jockey_n'],dtype=float)
    for _,day in z.groupby('race_date',sort=True):
        pending=[]
        for i,j,c,y in zip(day.index,day.jockey,day.course,day.top3):
            keys=[('j',j),('jc',j,c)]; a,b=(state[k] for k in keys)
            out.loc[i]=[sum(a)/(len(a)+20),sum(b)/(len(b)+20),len(a)]
            if pd.notna(expected.loc[i]): pending.append((keys,float(y-expected.loc[i])))
        for keys,r in pending:
            for k in keys: state[k].append(r)
    return out.astype('float32')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--years',type=int,default=5); p.add_argument('--trees',type=int,default=350); p.add_argument('--threads',type=int,default=12); p.add_argument('--validation-start',default='2024-01-01'); p.add_argument('--test-start',default='2026-01-01'); p.add_argument('--csv'); p.add_argument('--skip-adjusted',action='store_true'); a=p.parse_args()
    start,end=map(pd.Timestamp,(a.validation_start,a.test_start))
    if start>=end or min(a.trees,a.threads)<1 or a.years<0: raise ValueError('Invalid research settings')
    raw=pd.read_csv(a.csv) if a.csv else history(database()); raw=raw[pd.to_datetime(raw.race_date)<end]
    z=FeatureEngine().run(raw,progress=True).sort_values(KEY+['horse_no']).reset_index(drop=True)
    g=z.groupby(KEY); z=z[(g.top3.transform('sum')>=3)&(g.win.transform('sum')>=1)&(g.id.transform('size')>=3)].copy()
    x=matrix(z); experiments=groups(list(x.columns))
    if a.skip_adjusted: experiments.pop('adjusted_jockey')
    else: x=x.join(adjusted_features(z,x,a.years,a.trees,a.threads))
    out=OUT.parent/'v52_research'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    (out/'settings.json').write_text(json.dumps(vars(a),indent=2))
    summary=[]; breakdown=[]; folds=[]; importance=[]; predictions=[]
    def record(name,v,prob,feature_count):
        r=metrics(v,prob,prob); r.update(experiment=name,features=feature_count); summary.append(r)
        q=v[KEY+['horse_no','horse','jockey','trainer','top3','win','relevance']].copy(); q['probability']=prob; q['experiment']=name; predictions.append(q)
        for col in ['course','f_surface','f_distance','f_class_number']:
            # Use normalized race conditions; never split races by horse characteristics.
            labels=v.groupby(KEY)[col].transform('first')
            for label in labels.drop_duplicates():
                mask=labels.isna() if pd.isna(label) else labels.eq(label)
                if mask.any(): breakdown.append(dict(experiment=name,dimension=col,category=str(label),**metrics(v.loc[mask],prob[mask.to_numpy()],prob[mask.to_numpy()])))
        print(r,flush=True)
    for name,cols in experiments.items():
        parts=[]; scores=[]; d=start
        while d<end:
            nxt=min(d+pd.DateOffset(months=3),end); va=z[(z.race_date>=d)&(z.race_date<nxt)]; tr=subset(z,d,a.years)
            if len(va):
                m=classifier(a.trees); m.set_params(n_jobs=a.threads); m.fit(x.loc[tr.index,cols],tr.top3.astype(int)); prob=m.predict_proba(x.loc[va.index,cols])[:,1]; parts.append(va); scores.extend(prob)
                folds.append(dict(experiment=name,fold=str(d.date()),**metrics(va,prob,prob)))
                if name=='all':
                    import xgboost as xb
                    contrib=m.get_booster().predict(xb.DMatrix(x.loc[va.index,cols]),pred_contribs=True)[:,:-1]
                    importance.extend(dict(fold=str(d.date()),feature=c,mean_abs_shap=float(v),rows=len(va)) for c,v in zip(cols,np.abs(contrib).mean(axis=0)))
                print(name,d.date(),flush=True)
            d=nxt
        if not parts: raise ValueError('No validation races')
        v=pd.concat(parts); prob=np.asarray(scores); record(name,v,prob,len(cols))
        if name=='all': record('all_race_calibrated',v,race_calibrate(v,prob),len(cols))
        pd.DataFrame(summary).to_csv(out/'summary.csv',index=False); pd.DataFrame(folds).to_csv(out/'folds.csv',index=False); pd.DataFrame(breakdown).to_csv(out/'race_breakdown.csv',index=False)
    pp=pd.concat(predictions,ignore_index=True); pp.to_csv(out/'validation_predictions.csv',index=False)
    # Horse-level strata: probability metrics only, not rankings within incomplete races.
    from sklearn.metrics import brier_score_loss,log_loss
    rows=[]
    pp=pp.merge(z[KEY+['horse_no','f_horse_starts']],on=KEY+['horse_no'],validate='many_to_one'); pp['experience']=pd.cut(pp.f_horse_starts,[-1,0,5,15,np.inf],labels=['debut','1-5','6-15','16+'])
    for dim in ['jockey','experience']:
        for (name,label),q in pp.groupby(['experiment',dim],observed=True):
            rows.append(dict(experiment=name,dimension=dim,category=str(label),rides=len(q),actual_top3=q.top3.mean(),expected_top3=q.probability.mean(),brier=brier_score_loss(q.top3,q.probability),log_loss=log_loss(q.top3,q.probability,labels=[0,1])))
    pd.DataFrame(rows).to_csv(out/'horse_breakdown.csv',index=False)
    imp=pd.DataFrame(importance); imp['weighted']=imp.mean_abs_shap*imp.rows; g=imp.groupby('feature')[['weighted','rows']].sum(); (g.weighted/g.rows).sort_values(ascending=False).rename('mean_abs_shap').to_csv(out/'feature_importance.csv')
    print('Research complete:',out,flush=True)
if __name__=='__main__': main()
