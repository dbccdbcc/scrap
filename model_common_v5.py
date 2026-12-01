import os
from pathlib import Path
import pandas as pd
import numpy as np
from feature_engine_v5 import KEY
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'/'v5'

def database():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env'); load_dotenv()
    names=['DB_USER','DB_PASSWORD','DB_HOST','DB_NAME']
    missing=[n for n in names if not os.getenv(n)]
    if missing: raise RuntimeError('Missing database settings: '+', '.join(missing))
    return create_engine(URL.create('mysql+pymysql',username=os.environ['DB_USER'],password=os.environ['DB_PASSWORD'],host=os.environ['DB_HOST'],port=int(os.getenv('DB_PORT','3306')),database=os.environ['DB_NAME'],query={'charset':'utf8mb4'}))

def history(engine):
    sql = """
        SELECT id, race_date, course, race_no,
               race_info, horse_no, horse, jockey,
               trainer, act_wt, declared_wt, draw_no,
               pla, lbw, running_position,
               finish_time, win_odds, race_class,
               distance, surface, track, going
        FROM race_results
        WHERE race_date IS NOT NULL
    """

    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)

def metrics(frame,score,prob=None):
    from sklearn.metrics import brier_score_loss,log_loss,ndcg_score
    z=frame.copy(); z['_score']=score; z['_prob']=score if prob is None else prob
    values=[]
    for _,r in z.groupby(KEY,sort=False):
        if len(r)<3 or r.win.sum()<1 or r.top3.sum()<3: continue
        order=r.sort_values(['_score','horse_no'],ascending=[False,True]); picks=order.head(3)
        values.append([order.win.iloc[0],order.top3.iloc[0],int(picks.win.sum()>0),picks.top3.sum()/3,ndcg_score([r.relevance.to_numpy()],[r._score.to_numpy()],k=3)])
    if not values: raise ValueError('No evaluable races in period')
    m=dict(zip(['winner_accuracy','top_pick_top3','winner_in_top3','precision_at_3','ndcg_at_3'],np.mean(values,axis=0).tolist())); m['races']=len(values)
    if prob is not None:
        m['brier']=float(brier_score_loss(z.top3,z._prob)); m['log_loss']=float(log_loss(z.top3,z._prob,labels=[0,1]))
    return m
