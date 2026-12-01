"""Research only: compare feature groups on chronological validation; no model replacement."""
import argparse,json,os
import numpy as np
import pandas as pd
from feature_engine_v5 import FeatureEngine,matrix,KEY
from model_common_v5 import database,history,metrics,OUT
from train_model_v5 import classifier,subset

def main():
    p=argparse.ArgumentParser(); p.add_argument('--years',type=int,default=5); p.add_argument('--trees',type=int,default=350); p.add_argument('--threads',type=int,default=12); p.add_argument('--validation-start',default='2024-01-01'); p.add_argument('--test-start',default='2026-01-01'); p.add_argument('--csv'); a=p.parse_args()
    start=pd.Timestamp(a.validation_start); end=pd.Timestamp(a.test_start)
    raw=pd.read_csv(a.csv) if a.csv else history(database()); raw=raw[pd.to_datetime(raw.race_date)<end]
    z=FeatureEngine().run(raw,progress=True).sort_values(KEY+['horse_no']).reset_index(drop=True)
    g=z.groupby(KEY); z=z[(g.top3.transform('sum')>=3)&(g.win.transform('sum')>=1)&(g.id.transform('size')>=3)]
    full=matrix(z); cols=list(full.columns)
    jockey=lambda c:'jockey' in c
    groups={'all':cols,'no_jockey':[c for c in cols if not jockey(c)],'no_jockey_trainer':[c for c in cols if not c.startswith('f_jockey_trainer_')], 'horse_conditions':[c for c in cols if not jockey(c) and not any(t in c for t in ('trainer','draw_n','draw_win','draw_top3'))], 'jockey_only':[c for c in cols if jockey(c) and 'horse_' not in c and 'trainer' not in c]}
    results=[]
    for name,features in groups.items():
        parts=[]; scores=[]; d=start
        while d<end:
            nxt=min(d+pd.DateOffset(months=3),end); val=z[(z.race_date>=d)&(z.race_date<nxt)]; tr=subset(z,d,a.years)
            if len(val):
                model=classifier(a.trees); model.set_params(n_jobs=a.threads); model.fit(full.loc[tr.index,features],tr.top3.astype(int)); scores.extend(model.predict_proba(full.loc[val.index,features])[:,1]); parts.append(val)
                print(f'{name}: {d.date()}',flush=True)
            d=nxt
        m=metrics(pd.concat(parts),np.asarray(scores),np.asarray(scores)); m.update(experiment=name,features=len(features)); results.append(m); print(m,flush=True)
    OUT.mkdir(parents=True,exist_ok=True); pd.DataFrame(results).to_csv(OUT/'jockey_ablation_v51.csv',index=False); print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__': main()
