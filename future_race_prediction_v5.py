import argparse,json
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from feature_engine_v5 import FeatureEngine,matrix,KEY,VERSION,horse_name
from model_common_v5 import database,history,OUT,read_sql
from train_model_v5 import calibrate
from performance_v51 import historical_state
import time
from datetime import datetime, timezone
from prediction_history_v54 import ensure_table, archive, model_hash

OUTPUT=['id','race_date','course_raw','race_no','horse_no','horse','jockey','trainer','draw_no','act_wt','distance','race_class_raw','surface_raw','track_raw','going_raw','win_odds','place_odds','proba_top3','pred_top3','rank_in_race']

def write_db(engine,df,table,model_id,stamp):
    from sqlalchemy import text
    if table not in {'future_predictions_v4', 'future_predictions_v5'}:
        raise ValueError('Replacement is restricted to future_predictions_v4 or future_predictions_v5')
    if df.empty:
        raise ValueError('No predictions to save; existing predictions preserved')
    ddl=f'''CREATE TABLE IF NOT EXISTS `{table}` (id INT NOT NULL PRIMARY KEY,race_date DATE,course_raw VARCHAR(50),race_no INT,horse_no INT,horse VARCHAR(100),jockey VARCHAR(100),trainer VARCHAR(100),draw_no INT,act_wt INT,distance INT,race_class_raw VARCHAR(100),surface_raw VARCHAR(100),track_raw VARCHAR(100),going_raw VARCHAR(100),win_odds FLOAT,place_odds FLOAT,proba_top3 FLOAT,pred_top3 TINYINT,rank_in_race INT,updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4'''
    cols=','.join('`'+c+'`' for c in OUTPUT); vals=','.join(':'+c for c in OUTPUT)
    records=[]
    for r in df.to_dict('records'):
        records.append({k:None if pd.isna(v) else v.date() if isinstance(v,pd.Timestamp) else v.item() if isinstance(v,np.generic) else v for k,v in r.items()})
    # MySQL TRUNCATE implicitly commits. DELETE + INSERT is atomic on InnoDB.
    with engine.begin() as conn:
        conn.execute(text(ddl))
        storage = conn.execute(text('SELECT ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=:table'), {'table': table}).scalar()
        if str(storage).upper() != 'INNODB':
            raise RuntimeError('Replacement requires an InnoDB prediction table')
    ensure_table(engine)
    with engine.begin() as conn:
        run=archive(conn,records,model_id,stamp)
        conn.execute(text(f'DELETE FROM `{table}`'))
        conn.execute(text(f'INSERT INTO `{table}` ({cols}) VALUES ({vals})'), records)
    print(f'Archived prediction run {run} ({len(records)} rows).',flush=True)
    print(f'Replaced previous predictions in {table} with {len(records)} new rows.', flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--date',required=True,help='Meeting date YYYY-MM-DD'); p.add_argument('--course',choices=['ST','HV']); p.add_argument('--write-db',action='store_true'); p.add_argument('--table',default='future_predictions_v5'); p.add_argument('--history-csv'); p.add_argument('--card-csv'); p.add_argument("--no-cache",action="store_true"); a=p.parse_args(); started=time.monotonic()
    day=pd.Timestamp(a.date).normalize(); man=json.loads((OUT/'manifest.json').read_text())
    if man['version']!=VERSION: raise ValueError('Feature version mismatch; retrain')
    if day<=pd.Timestamp(man['training_end']): raise ValueError('Prediction date must be after model training end; use backtest for historical races')
    engine=database() if not (a.history_csv and a.card_csv) or a.write_db else None
    hist=pd.read_csv(a.history_csv) if a.history_csv else history(engine)
    if a.card_csv: card=pd.read_csv(a.card_csv)
    else:
        card=read_sql(engine, 'SELECT * FROM future_races WHERE race_date=:d', params={'d':day.date()})
    card=card[pd.to_datetime(card.race_date,errors='coerce').dt.normalize()==day]
    if a.course: card=card[card.course.str.upper()==a.course]
    if card.empty: raise ValueError('No race card for selected date/course')
    hist=hist[pd.to_datetime(hist.race_date,errors='coerce')<day]
    state=historical_state(hist,not a.no_cache); frame=state.run(hist.iloc[:0],card); frame=frame[~frame._history].copy()
    if frame.empty: raise ValueError('No valid future fields')
    model=XGBClassifier(); model.load_model(str(OUT/'top3_model.json')); x=matrix(frame,man['features'])
    frame['proba_top3']=calibrate(model.predict_proba(x)[:,1],man['calibration'])
    # Native TreeSHAP: contributions are additive in raw log-odds, before calibration.
    import xgboost as xgb
    contrib=model.get_booster().predict(xgb.DMatrix(x),pred_contribs=True)
    expl=pd.DataFrame(contrib[:,:-1],columns=x.columns,index=frame.index)
    expl.insert(0,'base_margin',contrib[:,-1])
    for k in reversed(['id','race_date','course','race_no','horse_no','horse','jockey']): expl.insert(0,k,frame[k])
    expl['proba_top3']=frame['proba_top3']
    xp=OUT/f'explanations_{day.date()}_{a.course or "ALL"}.csv'; expl.to_csv(xp,index=False,encoding='utf-8-sig')
    print('Saved actual TreeSHAP explanations to',xp,flush=True)
    for _,row in expl.groupby(['race_date','course','race_no']).proba_top3.idxmax().items():
        e=expl.loc[row]; v=e[x.columns].astype(float); top=v.abs().nlargest(5).index
        print(f"R{e.race_no} {e.horse} ({e.jockey}): "+', '.join(f'{k}={v[k]:+.3f}' for k in top),flush=True)

    frame=frame.sort_values(KEY+['proba_top3','horse_no'],ascending=[True,True,True,False,True]); frame['rank_in_race']=frame.groupby(KEY).cumcount()+1; frame['pred_top3']=(frame.rank_in_race<=3).astype(int)
    for c in ['course','race_class','surface','track','going']: frame[c+'_raw']=frame[c].fillna('UNK')
    frame['horse']=frame.horse.map(horse_name); out=frame[OUTPUT]; path=OUT/f'future_predictions_{day.date()}_{a.course or "ALL"}.csv'; out.to_csv(path,index=False,encoding='utf-8-sig')
    if a.write_db: write_db(engine,out,a.table,model_hash(),datetime.now(timezone.utc).replace(tzinfo=None))
    print(f'Saved {len(out)} predictions to {path}'+(f' and {a.table}' if a.write_db else ''),flush=True)
    print(f'Elapsed: {time.monotonic()-started:.1f}s',flush=True)
if __name__=='__main__': main()
