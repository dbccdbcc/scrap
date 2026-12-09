"""Local trusted cache. Exact content fingerprint, including historical corrections."""
import hashlib, pickle, os, time
from pathlib import Path
import pandas as pd
from feature_engine_v5 import FeatureEngine, VERSION
from model_common_v5 import OUT

CACHE=OUT/'history_state_v51.pkl'
ATTRS=('horses','last','starts','stats','pairs','speed','name_codes')
def fingerprint(df):
    df=df.sort_values('id').reset_index(drop=True)
    h=hashlib.sha256(repr([(c,str(df[c].dtype)) for c in df]).encode())
    h.update(pd.util.hash_pandas_object(df,index=False).values.tobytes())
    h.update(Path(__file__).with_name('feature_engine_v5.py').read_bytes())
    return h.hexdigest()

def snapshot(engine): return {k:dict(getattr(engine,k)) for k in ATTRS}
def restore(state):
    engine=FeatureEngine()
    for k in ATTRS: getattr(engine,k).update(state[k])
    return engine

def historical_state(hist,use_cache=True,path=CACHE):
    path=Path(path); hist=hist.copy(); hist['race_date']=pd.to_datetime(hist.race_date,errors='coerce').dt.normalize()
    digest=fingerprint(hist); engine=FeatureEngine(); tail=hist
    if use_cache and path.exists():
        try:
            # Only load this application's own trusted local cache; never import external pickle files.
            with path.open('rb') as f: cached=pickle.load(f)
            if cached['digest']==digest:
                print('Historical state cache hit.',flush=True); return restore(cached['state'])
            cutoff=pd.Timestamp(cached['end']); prefix=hist[hist.race_date<=cutoff]
            if len(prefix)==cached['count'] and fingerprint(prefix)==cached['digest']:
                engine=restore(cached['state']); tail=hist[hist.race_date>cutoff]
                print(f'Incremental cache update: {len(tail):,} new rows.',flush=True)
            else: print('History changed; rebuilding cache.',flush=True)
        except Exception as exc: print(f'Cache unavailable; rebuilding ({type(exc).__name__}).',flush=True)
    if len(tail): engine.run(tail,emit_history=False,progress=True)
    if use_cache and len(hist):
        path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(f'.{os.getpid()}.tmp')
        try:
            with tmp.open('wb') as f: pickle.dump(dict(digest=digest,end=hist.race_date.max(),count=len(hist),state=snapshot(engine)),f,protocol=4)
            os.replace(tmp,path)
        finally:
            if tmp.exists(): tmp.unlink()
    return engine
