"""Train independent top-three models; compare windows chronologically; save V5 only."""
import argparse,json,os,shutil
from datetime import datetime
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRanker
from sklearn.linear_model import LogisticRegression
from feature_engine_v5 import FeatureEngine,matrix,VERSION,KEY
from model_common_v5 import database,history,metrics,OUT

def classifier(trees):
    return XGBClassifier(n_estimators=trees,max_depth=5,learning_rate=.04,subsample=.85,colsample_bytree=.85,reg_lambda=5,min_child_weight=5,tree_method='hist',n_jobs=int(os.getenv("V5_THREADS","12")),random_state=42,eval_metric='logloss')

def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p)).reshape(-1,1)

def calibrate(p,cal):
    z=np.clip(cal['slope']*logit(p).ravel()+cal['intercept'],-35,35); return 1/(1+np.exp(-z))

def subset(z,end,years):
    m=z.race_date<end
    if years: m &= z.race_date>=end-pd.DateOffset(years=years)
    return z.loc[m]

def fit_predict(z,train,test,trees):
    x=matrix(train); model=classifier(trees); model.fit(x,train.top3.astype(int)); return model.predict_proba(matrix(test,list(x.columns)))[:,1]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trees',type=int,default=350); p.add_argument('--windows',default='2,3,5,10,0'); p.add_argument('--validation-start',default='2024-01-01'); p.add_argument('--test-start',default='2026-01-01'); p.add_argument('--end-date',default=None); p.add_argument('--csv',help='Optional historical CSV instead of MySQL'); a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(a.csv) if a.csv else history(database()); raw['race_date']=pd.to_datetime(raw.race_date,errors='coerce')
    if a.end_date: raw=raw[raw.race_date<=pd.Timestamp(a.end_date)]
    z=FeatureEngine().run(raw,progress=True); z=z.sort_values(KEY+['horse_no']).reset_index(drop=True)
    # Exclude implausible/incomplete groups from supervised fitting and evaluation.
    good=z.groupby(KEY).top3.transform('sum').ge(3)&z.groupby(KEY).win.transform('sum').ge(1)&z.groupby(KEY).id.transform('size').ge(3)
    print(f'Excluded {int((~good).sum())} rows from supervised learning (incomplete target groups).',flush=True); z=z[good].copy()
    vs=pd.Timestamp(a.validation_start); ts=pd.Timestamp(a.test_start)
    if not vs<ts: raise ValueError('validation-start must precede test-start')
    test=z[z.race_date>=ts]; windows=list(dict.fromkeys(int(x) for x in a.windows.split(',')))
    if not len(test) or not windows or min(windows)<0: raise ValueError('Need a nonempty test period and nonnegative windows')
    folds=[]; start=vs
    while start<ts:
        end=min(start+pd.DateOffset(months=3),ts); val=z[(z.race_date>=start)&(z.race_date<end)]
        if len(val): folds.append((start,val))
        start=end
    if not folds: raise ValueError('No validation folds')
    records=[]; predictions={}
    for years in windows:
        parts=[]; probs=[]
        for start,val in folds:
            tr=subset(z,start,years)
            if tr.top3.nunique()<2: raise ValueError(f'Insufficient training data before {start}')
            pred=fit_predict(z,tr,val,a.trees); parts.append(val); probs.extend(pred)
            print(f'Window {years or "all"}: validation {start.date()} ({len(val)} rows)',flush=True)
        v=pd.concat(parts); probs=np.asarray(probs); m=metrics(v,probs,probs); m['years']=years; records.append(m); predictions[years]=(v,probs)
        print(m,flush=True)
    # Primary selection criterion: top-three ranking precision; tie-break Brier.
    best=max(records,key=lambda x:(x['precision_at_3'],-x['brier']))['years']; v,probs=predictions[best]
    lr=LogisticRegression(C=100).fit(logit(probs),v.top3.astype(int)); cal={'slope':float(lr.coef_[0,0]),'intercept':float(lr.intercept_[0])}
    if cal['slope']<=0: cal={'slope':1.,'intercept':0.}
    tr=subset(z,ts,best); x=matrix(tr); cols=list(x.columns); clf=classifier(a.trees); clf.fit(x,tr.top3.astype(int)); cp=calibrate(clf.predict_proba(matrix(test,cols))[:,1],cal)
    report={'validation':records,'selected_years':best,'calibration':cal,'test_classifier':metrics(test,cp,cp),'test_start':str(ts.date()),'test_end':str(test.race_date.max().date())}
    # Compare ranker and simple form/market benchmarks on untouched test; not used to select classifier.
    rank=XGBRanker(n_estimators=a.trees,max_depth=5,learning_rate=.04,tree_method='hist',n_jobs=int(os.getenv("V5_THREADS","12")),random_state=42,objective='rank:ndcg',eval_metric='ndcg@3')
    rank.fit(x,tr.relevance.astype(int),group=tr.groupby(KEY,sort=False).size().to_numpy()); rp=rank.predict(matrix(test,cols)); report['test_ranker']=metrics(test,rp)
    report['test_recent_form']=metrics(test,-test.f_finish_mean3.fillna(1.1).to_numpy())
    odds=pd.to_numeric(test.win_odds,errors='coerce'); valid=odds.gt(0).groupby([test[k] for k in KEY]).transform('all')
    if valid.any(): report['test_market_favourite']=metrics(test[valid],-odds[valid].to_numpy())
    print(json.dumps(report,indent=2),flush=True)
    if (OUT/"manifest.json").exists():
        backup=OUT/"training_history"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"); backup.mkdir(parents=True)
        for name in ("manifest.json","backtest.json","window_comparison.csv","top3_model.json","rank_model.json","win_model.json"):
            if (OUT/name).exists(): shutil.copy2(OUT/name,backup/name)
        print("Previous model archived:",backup,flush=True)
    # Deployment refit includes the test period only AFTER evaluation is completed.
    cutoff=z.race_date.max()+pd.Timedelta(days=1); final=subset(z,cutoff,best); x=matrix(final); cols=list(x.columns)
    clf=classifier(a.trees); clf.fit(x,final.top3.astype(int)); clf.save_model(str(OUT/'top3_model.json'))
    rank.fit(x,final.relevance.astype(int),group=final.groupby(KEY,sort=False).size().to_numpy()); rank.save_model(str(OUT/'rank_model.json'))
    win=classifier(a.trees); win.fit(x,final.win.astype(int)); win.save_model(str(OUT/'win_model.json'))
    manifest={'version':VERSION,'features':cols,'training_end':str(z.race_date.max().date()),'years':best,'calibration':cal,'odds_used':False,'trees':a.trees}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)); (OUT/'backtest.json').write_text(json.dumps(report,indent=2)); pd.DataFrame(records).to_csv(OUT/'window_comparison.csv',index=False)
    print('Saved V5 models and backtest to',OUT,flush=True)
if __name__=='__main__': main()
