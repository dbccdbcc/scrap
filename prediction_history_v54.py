"""Append-only snapshots; conservative live evaluation using Hong Kong calendar dates."""
import argparse, hashlib, json, uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from feature_engine_v5 import horse_name, finish, norm
from model_common_v5 import database, read_sql, OUT
from race_schedule_v541 import ensure_schedule, seed_dec2
from safe_csv_v541 import export_csv

TABLE='prediction_history_v5'
HK=timezone(timedelta(hours=8))
FIELDS=['id','race_date','course_raw','race_no','horse_no','horse','jockey','trainer','draw_no','act_wt','distance','race_class_raw','surface_raw','track_raw','going_raw','win_odds','place_odds','proba_top3','pred_top3','rank_in_race']
DDL='''CREATE TABLE IF NOT EXISTS prediction_history_v5 (
 archive_id BIGINT AUTO_INCREMENT PRIMARY KEY, prediction_run_id CHAR(36) NOT NULL,
 predicted_at DATETIME(6) NOT NULL COMMENT 'UTC', model_version VARCHAR(30) NOT NULL,
 model_id CHAR(64) NOT NULL, id INT NOT NULL, race_date DATE NOT NULL,
 course_raw VARCHAR(50) NOT NULL, race_no INT NOT NULL, horse_no INT NOT NULL,
 horse VARCHAR(100), jockey VARCHAR(100), trainer VARCHAR(100), draw_no INT, act_wt INT,
 distance INT, race_class_raw VARCHAR(100), surface_raw VARCHAR(100), track_raw VARCHAR(100), going_raw VARCHAR(100),
 win_odds DOUBLE, place_odds DOUBLE, proba_top3 DOUBLE, pred_top3 TINYINT, rank_in_race INT,
 actual_position INT NULL, actual_top3 TINYINT NULL, evaluated_at DATETIME(6) NULL,
 UNIQUE KEY run_horse (prediction_run_id,race_date,course_raw,race_no,horse_no),
 KEY meeting (race_date,course_raw,race_no,predicted_at)
 ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4'''

def ensure_table(engine):
    with engine.begin() as conn:
        conn.execute(text(DDL))
        storage=conn.execute(text('SELECT ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=:t'),{'t':TABLE}).scalar()
        if str(storage).upper()!='INNODB': raise RuntimeError('History table must be InnoDB')

def model_hash(out=OUT):
    h=hashlib.sha256()
    for n in ('manifest.json','top3_model.json'):
        h.update(n.encode()); h.update((out/n).read_bytes())
    return h.hexdigest()

def archive(conn,records,model_id,stamp):
    run=str(uuid.uuid4()); cols=['prediction_run_id','predicted_at','model_version','model_id']+FIELDS
    sql='INSERT INTO '+TABLE+' ('+','.join('`'+c+'`' for c in cols)+') VALUES ('+','.join(':'+c for c in cols)+')'
    conn.execute(text(sql),[dict(r,prediction_run_id=run,predicted_at=stamp,model_version='5.0',model_id=model_id) for r in records])
    return run

KEY=['race_date','course_raw','race_no']
SCRATCH={'WV','WV-A','WX','WX-A','WXNR','NR','SCR','W/D'}
NONFINISH={'PU','UR','FE','F','DNF','TNP','RO','DISQ','DQ'}

def evaluate_frames(pred,results,schedule=None):
    """Select latest snapshot strictly before a verified scheduled cutoff; midnight fallback."""
    pred=pred.copy(); results=results.copy(); rows=[]; detail=[]
    if pred.empty: return pd.DataFrame(columns=KEY+['runs','status']),pd.DataFrame()
    pred['race_date']=pd.to_datetime(pred.race_date).dt.date
    pred['predicted_at']=pd.to_datetime(pred.predicted_at,utc=True)
    cutoffs={}
    if schedule is not None:
        for x in schedule.itertuples():
            k=(pd.Timestamp(x.race_date).date(),norm(x.course_raw),int(x.race_no))
            stamp=pd.to_datetime(x.scheduled_utc,utc=True,errors='coerce')
            if pd.notna(stamp) and stamp.tz_convert(HK).date()==k[0]:
                cutoffs[k]=min(cutoffs.get(k,stamp),stamp)
    pred['course_raw']=pred.course_raw.map(norm)
    results['race_date']=pd.to_datetime(results.race_date).dt.date
    results['course_raw']=results.course.map(norm)
    results['horse_no']=pd.to_numeric(results.horse_no,errors='coerce')
    results['name']=results.horse.map(horse_name); results['status']=results.pla.map(norm)
    results['position']=results.pla.map(finish)
    groups={k:g for k,g in results.groupby(KEY)}
    for key,g in pred.groupby(KEY):
        r=dict(zip(KEY,key)); r['runs']=g.prediction_run_id.nunique(); r['status']='No pre-date snapshot'
        cutoff=cutoffs.get(key)
        if cutoff is None:
            eligible=g[g.predicted_at.dt.tz_convert(HK).dt.date < g.race_date]
            r['cutoff_basis']='HK midnight (schedule unavailable)'
            r['cutoff_utc']=pd.Timestamp(key[0]).tz_localize(HK).tz_convert('UTC').isoformat()
        else:
            eligible=g[g.predicted_at<cutoff]
            r['cutoff_basis']='Official scheduled time (not actual start)'
            r['cutoff_utc']=cutoff.isoformat()
            r['status']='No pre-start snapshot'
        
        if eligible.empty: rows.append(r); continue
        last=eligible.sort_values(['predicted_at','prediction_run_id']).iloc[-1]
        p=eligible[eligible.prediction_run_id==last.prediction_run_id].copy()
        r.update(prediction_run_id=last.prediction_run_id,predicted_at=last.predicted_at.isoformat(),model_id=last.model_id,status='Pending results')
        a=groups.get(key)
        if a is None: rows.append(r); continue
        if a.status.isin({'VOID','ABANDONED','CANCELLED'}).any():
            r['status']='Void or cancelled'; rows.append(r); continue
        a=a[~a.status.isin(SCRATCH)].copy()
        # Ignore empty placeholders, but not unknown outcomes with real horse numbers.
        a=a[a.horse_no.notna() & (a.horse_no>0)]
        if a.empty: rows.append(r); continue
        if a.horse_no.duplicated().any() or p.horse_no.duplicated().any() or not (a.position.notna()|a.status.isin(NONFINISH)).all():
            r['status']='Incomplete or ambiguous results'; rows.append(r); continue
        # Require exact starter set after explicit scratches only.
        raw=groups[key]; scratched=set(raw.loc[raw.status.isin(SCRATCH),'horse_no'].dropna())
        p=p[~p.horse_no.isin(scratched)].copy()
        if set(p.horse_no)!=set(a.horse_no):
            r['status']='Starter mismatch'; rows.append(r); continue
        z=p.merge(a[['horse_no','name','position','status']],on='horse_no',validate='one_to_one')
        if not (z.horse.map(horse_name)==z.name).all() or len(z)<3 or (z.position==1).sum()<1 or (z.position<=3).sum()<3:
            r['status']='Identity mismatch or incomplete finish'; rows.append(r); continue
        # Do not score incomplete result sets with missing finishing positions.
        pos=sorted(set(z.position.dropna().astype(int)))
        if any(x>len(z) for x in pos) or any(x not in pos for x in range(1,max(pos)+1) if x not in {int(v)+i for v,n in z.position.value_counts().items() for i in range(1,int(n))}):
            r['status']='Incomplete finishing sequence'; rows.append(r); continue
        z=z.sort_values(['rank_in_race','horse_no']); z['actual_top3']=(z.position<=3).astype(int); picks=z.head(3)
        r.update(status='Evaluated',starters=len(z),winner_accuracy=int(z.position.iloc[0]==1),top_pick_top3=int(z.actual_top3.iloc[0]),winner_in_top3=int((picks.position==1).any()),precision_at_3=float(picks.actual_top3.mean()),brier=float(((z.proba_top3-z.actual_top3)**2).mean()))
        rows.append(r)
        for x in z.itertuples(): detail.append({'archive_id':int(x.archive_id),'actual_position':None if pd.isna(x.position) else int(x.position),'actual_top3':int(x.actual_top3)})
    return pd.DataFrame(rows),pd.DataFrame(detail)

def run_evaluation(engine):
    ensure_table(engine)
    pred=read_sql(engine,'SELECT * FROM '+TABLE)
    results=read_sql(engine,'SELECT r.race_date,r.course,r.race_no,r.horse_no,r.horse,r.pla FROM race_results r JOIN (SELECT DISTINCT race_date FROM '+TABLE+') d ON r.race_date=d.race_date')
    seed_dec2(engine)
    schedule=read_sql(engine,'SELECT * FROM race_schedule')
    report,detail=evaluate_frames(pred,results,schedule)
    records=[dict(archive_id=int(x.archive_id),actual_position=None if pd.isna(x.actual_position) else int(x.actual_position),actual_top3=int(x.actual_top3)) for x in detail.itertuples()]
    with engine.begin() as conn:
        conn.execute(text('UPDATE '+TABLE+' SET actual_position=NULL,actual_top3=NULL,evaluated_at=NULL WHERE evaluated_at IS NOT NULL'))
        if records:
            conn.execute(text('UPDATE '+TABLE+' SET actual_position=:actual_position,actual_top3=:actual_top3,evaluated_at=UTC_TIMESTAMP(6) WHERE archive_id=:archive_id'),records)
    folder=OUT.parent/'live_history'; folder.mkdir(parents=True,exist_ok=True)
    report_path=export_csv(report,folder/'race_evaluation.csv')
    archive_path=export_csv(read_sql(engine,'SELECT * FROM '+TABLE),folder/'prediction_archive.csv')
    print('Report:',report_path,'Archive:',archive_path,flush=True)
    if not report.empty:
        print(report.status.value_counts().to_string(),flush=True)
        valid=report[report.status=='Evaluated']
        if len(valid):
            for col in ['winner_accuracy','top_pick_top3','winner_in_top3','precision_at_3','brier']: print(f'{col}: {valid[col].mean():.4f}',flush=True)
    else: print('No archived predictions yet.',flush=True)
    print('Saved live history reports to',folder,flush=True)
    return report

if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args(); run_evaluation(database())
