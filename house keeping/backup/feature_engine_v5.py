"""Shared point-in-time features. All outcomes enter state AFTER the entire meeting date."""
from collections import defaultdict, deque
import re, math
import numpy as np
import pandas as pd

KEY = ['race_date','course','race_no']
VERSION = '5.0'
CAT = ['course','race_class','surface','track','going']

def norm(x):
    return '' if pd.isna(x) else re.sub(r'\s+', ' ', str(x).strip().upper())

def horse_name(x): return re.sub(r'\s*\([A-Z]+\d+\)\s*$', '', norm(x)).strip()
def horse_code(x):
    m = re.search(r'\(([A-Z]+\d+)\)\s*$', norm(x)); return m.group(1) if m else ''
def num(x):
    try:
        v=float(x); return v if math.isfinite(v) else np.nan
    except (ValueError,TypeError): return np.nan

def finish(x):
    m=re.fullmatch(r'(\d+)(?:\s*DH|\s*=)?',norm(x)); return int(m.group(1)) if m and int(m.group(1))>0 else np.nan

def seconds(x):
    m=re.fullmatch(r'(\d+)[:.](\d{2})[.](\d+)',norm(x))
    if not m or int(m.group(2))>=60: return np.nan
    v=int(m.group(1))*60+int(m.group(2))+float('0.'+m.group(3)); return v if 35<=v<=250 else np.nan

def lengths(x,p):
    s=norm(x)
    if p==1: return 0.
    # Small margins are approximate lengths, not official timing conversions.
    aliases={'NOSE':.05,'NS':.05,'NSE':.05,'SH':.1,'SHORT HEAD':.1,'HD':.2,'HEAD':.2,'N':.3,'NK':.3,'NECK':.3}
    if s in aliases: return aliases[s]
    m=re.fullmatch(r'(?:(\d+)[- ])?(\d+)/(\d+)',s)
    if m and int(m.group(3)): return int(m.group(1) or 0)+int(m.group(2))/int(m.group(3))
    v=num(s); return v if v>=0 else np.nan

def conditions(r):
    info=norm(r.get('race_info')); c=norm(r.get('race_class')); d=num(r.get('distance'))
    m=re.search(r'\b(CLASS|GROUP)\s*(\d+)\b',c or info)
    c=' '.join(m.groups()) if m else (c if c not in ('N/A','') else 'UNK')
    if not 800<=d<=3000:
        m=re.search(r'\b(\d{3,4})\s*M\b',info); d=float(m.group(1)) if m else np.nan
    s=norm(r.get('surface')); t=norm(r.get('track')); g=norm(r.get('going'))
    if re.search(r'ALL\s*WEATHER|AWT|DIRT',s+' '+t): s=t='AWT'
    else:
        if 'TURF' in s: s='TURF'
        m=re.search(r'\b([A-E](?:\s*\+\s*\d+)?)\b',t); t=re.sub(r'\s+','',m.group(1)) if m else 'UNK'
    if s not in ('TURF','AWT'): s='UNK'
    if g not in ('GOOD','GOOD TO FIRM','GOOD TO YIELDING','YIELDING','YIELDING TO SOFT','SOFT','FIRM','WET FAST','FAST','SLOW','HEAVY','WET SLOW','STANDARD'): g='UNK'
    return c,d,s,t,g

def prepare(df, historical):
    df=df.copy(); df['race_date']=pd.to_datetime(df.race_date,errors='coerce').dt.normalize()
    df['course']=df.course.map(norm); df['race_no']=pd.to_numeric(df.race_no,errors='coerce'); df['horse_no']=pd.to_numeric(df.horse_no,errors='coerce')
    df['horse_name']=df.horse.map(horse_name); df['horse_code']=df.horse.map(horse_code)
    ok=df.race_date.notna() & df.course.isin(['ST','HV']) & df.race_no.between(1,20) & df.horse_no.between(1,99) & (df.horse_no%1==0) & ~df.horse_name.isin(['','N/A','FIELD','-'])
    if historical:
        df['position']=df.pla.map(finish)
        # Exclude scratches and unknown result statuses. Non-finishers explicitly identified below.
        df['nonfinish']=df.pla.map(norm).isin(['PU','UR','FE','F','DNF','TNP','RO','DISQ','DQ'])
        ok &= df.position.notna() | df.nonfinish
    df=df.loc[ok].copy(); df['race_no']=df.race_no.astype(int); df['horse_no']=df.horse_no.astype(int)
    before=len(df); df=df.sort_values('id').drop_duplicates(KEY+['horse_no'],keep='last')
    print(f"{'History' if historical else 'Card'}: {len(df):,} valid rows; {int((~ok).sum()):,} excluded; {before-len(df):,} duplicate rows collapsed",flush=True)
    for col in ['jockey','trainer']: df[col]=df[col].map(norm)
    return df.sort_values(KEY+['horse_no']).reset_index(drop=True)

# Outcome vector indices: finish percentile, win, top3, lengths, early position, gain,
# speed relative to earlier comparable winners, carried weight, body weight, distance, class.
N=11

def avg(rows,i):
    vals=[r[i] for r in rows if np.isfinite(r[i])]; return float(np.mean(vals)) if vals else np.nan

def rate(rows,i,prior,strength=8):
    vals=[r[i] for r in rows if np.isfinite(r[i])]; return (sum(vals)+prior*strength)/(len(vals)+strength)

def class_num(c):
    m=re.fullmatch(r'CLASS (\d+)',c); return float(m.group(1)) if m else np.nan

class FeatureEngine:
    def __init__(self):
        self.horses=defaultdict(lambda:deque(maxlen=100)); self.last={}; self.starts=defaultdict(int)
        self.stats=defaultdict(lambda:deque(maxlen=200)); self.pairs=defaultdict(lambda:deque(maxlen=20)); self.speed=defaultdict(lambda:deque(maxlen=200))
        self.name_codes=defaultdict(set)
    def identity(self,r):
        name=r['horse_name']; code=r['horse_code']; known=self.name_codes[name]
        if code: return 'C:'+code
        return 'C:'+next(iter(known)) if len(known)==1 else 'N:'+name if not known else 'AMBIG:'+str(r['id'])
    def contexts(self,r,h,c,d,s,t,g):
        j=r['jockey']; tr=r['trainer']; draw=num(r.get('draw_no'))
        return {'jockey':('j',j) if j else None,'trainer':('t',tr) if tr else None,
                'horse_jockey':('hj',h,j) if j else None,'jockey_trainer':('jt',j,tr) if j and tr else None,
                'horse_trainer':('ht',h,tr) if tr else None,'horse_course':('hc',h,r['course']),
                'horse_distance':('hd',h,d) if np.isfinite(d) else None,'horse_surface':('hs',h,s) if s!='UNK' else None,
                'horse_class':('hcl',h,c) if c!='UNK' else None,'horse_going':('hg',h,g) if g!='UNK' else None,
                'draw':('draw',r['course'],d,s,t,draw) if np.isfinite(d) and np.isfinite(draw) and s!='UNK' and t!='UNK' else None,
                'jockey_course':('jc',j,r['course']) if j else None}
    def run(self,hist,future=None,emit_history=True,progress=False):
        hist=prepare(hist,True); hist['_history']=True
        if future is not None:
            future=prepare(future,False); future['_history']=False
            allrows=future.reset_index(drop=True) if hist.empty else hist.reset_index(drop=True) if future.empty else pd.concat([hist,future],ignore_index=True,sort=False)
        else: allrows=hist
        output=[]
        groups=allrows.groupby('race_date',sort=True)
        for step,(day,dayrows) in enumerate(groups,1):
            if progress and (step==1 or step%100==0 or step==groups.ngroups):
                print(f'Feature dates: {step}/{groups.ngroups}',flush=True)
            pending=[]
            # Resolve codes only from prior dates; current card codes themselves are safe.
            for (_,course,race_no,is_hist),race in dayrows.groupby(KEY+['_history'],sort=False):
                rs=race.to_dict('records'); size=len(rs)
                if size<2: continue
                ids=[self.identity(r) for r in rs]
                feats=[]; outcomes=[]
                for r,h in zip(rs,ids):
                    c,d,s,t,g=conditions(r); weight=num(r.get('act_wt')); draw=num(r.get('draw_no')); cl=class_num(c)
                    history=list(self.horses[h]); last=history[-1] if history else [np.nan]*N
                    f={'field_size':size,'distance':d,'weight':weight,'draw':draw,'draw_relative':draw/size,'class_number':cl,
                       'horse_starts':self.starts[h], 'days_since':(day-self.last[h]).days if h in self.last else np.nan,
                       'weight_change':weight-last[7],'distance_change':d-last[9],'class_change':cl-last[10], 'last_body_weight':last[8],
                       'last_finish':last[0],'last_speed':last[6]}
                    for col,val in zip(CAT,[course,c,s,t,g]): f[col]=val
                    for w in (3,5,10):
                        tail=history[-w:]
                        for i,n in [(0,'finish'),(3,'lbw'),(4,'early'),(5,'gain'),(6,'speed')]: f[f'{n}_mean{w}']=avg(tail,i)
                        f[f'win_rate{w}']=rate(tail,1,1/12,4); f[f'top3_rate{w}']=rate(tail,2,.25,4)
                    f['career_form']=avg(history,0); f['form_trend']=avg(history[-3:],0)-avg(history[-6:-3],0)
                    ctx=self.contexts(r,h,c,d,s,t,g)
                    for n,k in ctx.items():
                        rows=self.stats[k] if k is not None else []
                        f[n+'_n']=len(rows); f[n+'_win']=rate(rows,1,1/12); f[n+'_top3']=rate(rows,2,.25)
                    hh=[v for other in ids if other!=h for v in self.pairs.get((h,other),[])]
                    f['h2h_n']=len(hh); f['h2h_rate']=(sum(hh)+2)/(len(hh)+4)
                    feats.append(f)
                    if is_hist:
                        p=r['position']; win=float(p==1); top=float(p<=3); pct=(p-1)/max(size-1,1) if np.isfinite(p) else 1.
                        raw=norm(r.get('running_position')); pos=[int(v) for v in raw.split()] if re.fullmatch(r'\d+(?: \d+)+',raw) else []
                        early=(pos[0]-1)/max(size-1,1) if pos and all(1<=v<=size for v in pos) else np.nan
                        gain=(pos[0]-pos[-1])/max(size-1,1) if np.isfinite(early) else np.nan
                        tm=seconds(r.get('finish_time')); sk=(course,d,s,c,g); fallback=(course,d,s,c)
                        bench=self.speed.get(sk,[]) if len(self.speed.get(sk,[]))>=10 else self.speed.get(fallback,[])
                        speed=(float(np.median(bench))-tm)/d*1000 if len(bench)>=10 and np.isfinite(tm) and np.isfinite(d) else np.nan
                        v=(pct,win,top,lengths(r.get('lbw'),p),early,gain,speed,weight,num(r.get('declared_wt')),d,cl)
                        outcomes.append((r,h,v,ctx,p,tm,sk,fallback))
                for f,r in zip(feats,rs):
                    for n in ['weight','draw','finish_mean3','speed_mean3','jockey_top3','horse_distance_top3','early_mean5']:
                        vals=[z[n] for z in feats if np.isfinite(z[n])]; f[n+'_relative']=f[n]-float(np.mean(vals)) if vals else np.nan
                    earlys=[z['early_mean5'] for z in feats if np.isfinite(z['early_mean5'])]
                    f['front_runner_share']=sum(v<=.25 for v in earlys)/len(earlys) if earlys else np.nan
                    meta={k:r.get(k) for k in ['id','race_date','course','race_no','horse_no','horse','jockey','trainer','draw_no','act_wt','distance','race_class','surface','track','going','win_odds','place_odds','_history']}
                    if is_hist:
                        p=r['position']; meta.update(win=int(p==1),top3=int(p<=3),relevance=max(0,4-int(p)) if np.isfinite(p) else 0)
                    if emit_history or not is_hist: output.append({**meta,**{'f_'+k:v for k,v in f.items()}})
                if is_hist: pending.append(outcomes)
            # No race on this date can influence any feature on this date.
            for outcomes in pending:
                for r,h,v,ctx,p,tm,sk,fb in outcomes:
                    self.horses[h].append(v); self.last[h]=day; self.starts[h]+=1
                    if r['horse_code']: self.name_codes[r['horse_name']].add(r['horse_code'])
                    for k in ctx.values():
                        if k is not None: self.stats[k].append(v)
                    if p==1 and np.isfinite(tm) and np.isfinite(sk[1]): self.speed[sk].append(tm); self.speed[fb].append(tm)
                    for _,other,_,_,q,*_ in outcomes:
                        if h!=other and np.isfinite(p) and np.isfinite(q): self.pairs[h,other].append(float(p<q)+.5*float(p==q))
        return pd.DataFrame(output)

def matrix(frame,columns=None):
    x=frame[[c for c in frame if c.startswith('f_')]].copy()
    x=pd.get_dummies(x,columns=['f_'+c for c in CAT],dtype=float)
    if columns is not None: x=x.reindex(columns=columns,fill_value=0)
    return x.astype('float32').replace([np.inf,-np.inf],np.nan)
