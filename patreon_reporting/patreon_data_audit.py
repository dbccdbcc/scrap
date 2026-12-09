"""Independent, read-only audit. No production imports or database writes."""
import argparse, json, os, re, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ['race_date','course','race_no']
COLS = KEY + ['horse_no','horse','pla','race_info','race_class','distance','surface','track','going','jockey','trainer','act_wt','declared_wt','draw_no','lbw','running_position','finish_time','win_odds']
SCRATCH = {'WV','WV-A','WX','WX-A','WXNR','NR','SCR','W/D'}
NONFINISH = {'PU','UR','FE','F','DNF','TNP','RO','DISQ','DQ'}
# Verified official cancellation; never treat an unknown gap as a cancellation.
CANCELLED = {('2026-11-14','ST',6): 'https://www.hkjc.com/english/pressrelease/mcs01_showhtml.asp?SelType=NEWS&filename=20261114_145640_E_NEWS.htm'}
MISSING = {'','N/A','NA','NONE','NULL','-','UNK','NAN'}

def norm(v):
    s = '' if pd.isna(v) else re.sub(r'\s+',' ',str(v).strip().upper())
    return '' if s in MISSING else s

def number(s):
    return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan)

def margin(v):
    s=norm(v)
    aliases={'NOSE':.05,'NS':.05,'NSE':.05,'SH':.1,'SHORT HEAD':.1,'HD':.2,'HEAD':.2,'N':.3,'NK':.3,'NECK':.3}
    if s in aliases: return aliases[s]
    m=re.fullmatch(r'(?:(\d+)[- ])?(\d+)/(\d+)',s)
    if m and int(m[3]): return int(m[1] or 0)+int(m[2])/int(m[3])
    try:
        x=float(s); return x if np.isfinite(x) and x>=0 else np.nan
    except ValueError: return np.nan

def seconds(v):
    m=re.fullmatch(r'(\d+)[:.](\d{2})\.(\d+)',norm(v))
    if m and int(m[2])<60:
        x=int(m[1])*60+int(m[2])+float('0.'+m[3]); return x if 35<=x<=250 else np.nan
    return np.nan

def load(args):
    if args.csv:
        return pd.read_csv(args.csv,low_memory=False), 'CSV (offline; schema not verified)', []
    import pymysql
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    required=['DB_HOST','DB_USER','DB_NAME']
    if any(not os.getenv(k) for k in required): raise ValueError('Missing DB_HOST, DB_USER or DB_NAME in project .env')
    conn=pymysql.connect(host=os.environ['DB_HOST'],user=os.environ['DB_USER'],password=os.getenv('DB_PASSWORD',''),database=os.environ['DB_NAME'],port=int(os.getenv('DB_PORT','3306')),charset='utf8mb4',connect_timeout=15,read_timeout=120,autocommit=False)
    try:
        with conn.cursor() as c:
            c.execute('START TRANSACTION READ ONLY')
            c.execute('SHOW COLUMNS FROM race_results')
            schema=[dict(field=r[0],type=r[1],nullable=r[2],key=r[3]) for r in c.fetchall()]
            missing=set(COLS)-{r['field'] for r in schema}
            if missing: raise ValueError('Missing database columns: '+', '.join(sorted(missing)))
            c.execute('SELECT '+','.join('`'+x+'`' for x in COLS)+' FROM `race_results` WHERE `race_date` < %s',(args.before,))
            df=pd.DataFrame.from_records(c.fetchall(),columns=COLS)
        return df,'MySQL read-only transaction',schema
    finally:
        conn.rollback(); conn.close()

def audit(raw,before, *, return_context=False):
    missing=set(COLS)-set(raw.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    d=raw[COLS].copy(); d['race_date']=pd.to_datetime(d.race_date,errors='coerce').dt.normalize()
    for c in ['course','horse','pla','race_class','surface','track','going','jockey','trainer','race_info']: d[c]=d[c].map(norm)
    for c in ['race_no','horse_no','distance','act_wt','declared_wt','draw_no','win_odds']: d[c]=number(d[c])
    validkey=d.race_date.notna() & d.course.isin(['ST','HV']) & d.race_no.between(1,20) & d.race_no.mod(1).eq(0)
    invalid_keys=int((~validkey).sum()); d=d[validkey & (d.race_date<pd.Timestamp(before))].copy()
    d['position']=number(d.pla.str.extract(r'^(\d+)(?:\s*DH|\s*=)?$')[0]); d.loc[d.position.lt(1),'position']=np.nan
    d['scratch']=d.pla.isin(SCRATCH); d['nonfinish']=d.pla.isin(NONFINISH)
    d['known']=d.scratch|d.nonfinish|d.position.notna()
    d['validhorse']=d.horse_no.between(1,99)&d.horse_no.mod(1).eq(0)&d.horse.ne('')
    # Withdrawn horses replaced by reserves may have blank or reused numbers.
    # Validate actual starters only; retain scratch rows for the audit counts.
    d['invalid_starter']=~d.scratch & ~d.validhorse
    d['invalid_scratch']=d.scratch & ~d.validhorse
    d['duplicate']=False
    d.loc[~d.scratch,'duplicate']=d.loc[~d.scratch].duplicated(KEY+['horse_no'],keep=False)

    d['top3']=d.position.between(1,3).astype(int)
    d['starter']=~d.scratch
    g=d.groupby(KEY,sort=True)
    quality=g.agg(rows=('horse_no','size'),starters=('starter','sum'),top3=('top3','sum'),unknown=('known',lambda x:int((~x).sum())),invalid_horse=('invalid_starter','sum'),scratch_invalid_horse=('invalid_scratch','sum'),withdrawals=('scratch','sum'),duplicates=('duplicate','sum'),winners=('position',lambda x:int(x.eq(1).sum())))
    quality['eligible']=(quality.starters>=4)&(quality.top3>=3)&(quality.winners>=1)&quality.unknown.eq(0)&quality.invalid_horse.eq(0)&quality.duplicates.eq(0)
    # Competition ranking permits dead heats, e.g. 1,2,3,3,5.
    def consistent(x):
        p=sorted(x.dropna().astype(int)); counts={v:p.count(v) for v in set(p)}; expected=1
        for pos,n in sorted(counts.items()):
            if pos!=expected:return False
            expected+=n
        return bool(p)
    quality['rank_consistent']=g.position.agg(consistent)
    quality['eligible'] &= quality.rank_consistent
    latest=quality.tail(200).copy() # do not silently backfill excluded recent races
    good=latest[latest.eligible].index
    # Historical context only from structurally eligible races.
    h=d.merge(quality.loc[quality.eligible,[]].reset_index(),on=KEY,how='inner')
    h=h[h.starter].copy().sort_values(KEY+['horse_no'])
    h['race_id']=h.groupby(KEY).ngroup()
    h['field_size']=h.groupby(KEY).horse_no.transform('size')
    h['surface']=h.surface.map(lambda s:'AWT' if re.search(r'ALL\s*WEATHER|AWT|DIRT',s) else 'TURF' if 'TURF' in s else '')
    h['track']=h.track.str.extract(r'\b([A-E](?:\s*\+\s*\d+)?)\b')[0].fillna('').str.replace(' ','',regex=False)
    h.loc[h.surface.eq('AWT'),'track']='AWT'
    h['distance']=h.distance.where(h.distance.between(800,3000))
    h['class_no']=number(h.race_class.str.extract(r'^CLASS\s+(\d+)$')[0])
    h['class_no']=h.class_no.where(h.class_no.between(1,5))
    h['draw_no']=h.draw_no.where(h.draw_no.between(1,30)&h.draw_no.mod(1).eq(0))
    h['win_odds']=h.win_odds.where(h.win_odds.gt(0))
    # Relative draw/market only when entire field is available and draws unique.
    for c in ['draw_no','win_odds']:
        gg=h.groupby(KEY)[c]; complete=gg.transform('count').eq(h.field_size)
        if c=='draw_no': complete &= gg.transform('nunique').eq(h.field_size)
        rank=gg.rank(method='min').where(complete)
        if c=='draw_no': h['draw_group']=pd.cut((rank-.5)/h.field_size,[0,1/3,2/3,1],labels=['Inside','Middle','Outside']).astype(object)
        else:
            h['market_rank']=rank
            h['market_group']=pd.cut(rank,[0,1,2,4,7,np.inf],labels=['1','2','3-4','5-7','8+']).astype(object)
    def positions(v):
        s=norm(v)
        return [int(x) for x in re.findall(r'\d+',s)] if re.fullmatch(r'\d+(?:[\s,\-]+\d+)+',s) else []
    pos=h.running_position.map(positions)
    h['early']=pos.map(lambda p:p[0] if p else np.nan); h['late']=pos.map(lambda p:p[-2] if len(p)>=3 else np.nan)
    h['early']=h.early.where(h.early.between(1,h.field_size)); h['late']=h.late.where(h.late.between(1,h.field_size))
    h['style']=pd.cut((h.early-1)/h.field_size,[-.001,.25,.5,.75,1],right=False,labels=['Front quarter','Second quarter','Third quarter','Rear quarter']).astype(object)
    h['gain']=(h.early-h.position)/(h.field_size-1)
    h['burden']=100*h.act_wt.where(h.act_wt.between(90,160))/h.declared_wt.where(h.declared_wt.between(700,1600))
    h['burden_band']=pd.cut(h.burden,[0,11,12,13,14,100],labels=['<=11','11-12','12-13','13-14','>14']).astype(object)
    h['margin']=h.lbw.map(margin); h.loc[h.position.eq(1),'margin']=0
    h['seconds']=h.finish_time.map(seconds)
    h['code']=h.horse.str.extract(r'\(([A-Z]+\d+)\)$')[0]
    # Same-day repeated identities are ambiguous: exclude them from prior-run matching.
    known=h[h.code.notna() & ~h.duplicated(['code','race_date'],keep=False)].copy()
    prev=known.groupby('code',sort=False)
    known['rest_days']=(known.race_date-prev.race_date.shift()).dt.days
    known['previous_margin']=prev.margin.shift(); known['previous_position']=prev.position.shift()
    known['class_change']=known.class_no-prev.class_no.shift()
    known['weight_change']=known.declared_wt.where(known.declared_wt.between(700,1600))-prev.declared_wt.shift().where(lambda s:s.between(700,1600))
    for c in ['rest_days','previous_margin','previous_position','class_change','weight_change']: h[c]=known[c]
    h['rest_band']=pd.cut(h.rest_days,[0,14,28,60,120,np.inf],labels=['1-14','15-28','29-60','61-120','121+']).astype(object)
    h['prior_margin_band']=np.select([h.previous_position.eq(1),h.previous_position.gt(1)&h.previous_margin.le(1),h.previous_position.gt(1)&h.previous_margin.gt(1)],['Won','Lost <=1 length','Lost >1 length'],default='')
    h['class_band']=np.select([h.class_change.lt(0),h.class_change.eq(0),h.class_change.gt(0)],['Up','Same','Down'],default='')
    h['weight_band']=pd.cut(h.weight_change,[-np.inf,-20,-5,5,20,np.inf],labels=['Loss >20','Loss 5-20','Stable','Gain 5-20','Gain >20']).astype(object)
    w=h.merge(pd.DataFrame(index=good).reset_index(),on=KEY,how='inner')
    specs=[('draw_course_distance',['course','surface','distance','draw_group']),('draw_rail',['course','surface','distance','track','draw_group']),('draw_style',['course','surface','draw_group','style']),('style_distance',['course','surface','distance','style']),('market',['market_group']),('market_course',['course','market_group']),('favourite_draw',['course','draw_group']),('jockey',['jockey']),('jockey_trainer',['jockey','trainer']),('burden_distance',['course','surface','distance','burden_band']),('prior_margin',['prior_margin_band']),('rest',['rest_band']),('class_change',['class_band']),('weight_change',['weight_band']),('closing',['course','surface','distance','style']),('speed',['course','surface','distance','track','going','race_class']),('surprise',['course','surface','distance'])]
    rows=[]
    for name,cols in specs:
        sub=w.copy()
        if name=='favourite_draw': sub=sub[sub.market_rank.eq(1)]
        if name=='closing': sub=sub[sub.gain.notna()]
        if name=='speed': sub=sub[sub.position.eq(1)&sub.seconds.notna()]
        if name=='surprise': sub=sub[sub.top3.eq(1)&sub.market_rank.notna()]
        sub=sub.dropna(subset=cols)
        for c in cols: sub=sub[sub[c].ne('')]
        for vals,part in sub.groupby(cols,observed=True,sort=True):
            n=len(part); races=part.race_id.nunique(); distinct=part.code.nunique()
            gate='READY' if n>=60 and races>=20 else 'EXPLORATORY' if n>=30 and races>=10 else 'SUPPRESS'
            if name=='speed': gate='READY' if races>=20 else 'EXPLORATORY' if races>=10 else 'SUPPRESS'
            if name=='surprise': gate='READY' if races>=20 else 'EXPLORATORY' if races>=10 else 'SUPPRESS'
            vals=vals if isinstance(vals,tuple) else (vals,)
            rows.append(dict(analysis=name,group=' | '.join(f'{c}={v}' for c,v in zip(cols,vals)),starts=n,races=races,known_distinct_horses=distinct,gate=gate))
    groups=pd.DataFrame(rows,columns=['analysis','group','starts','races','known_distinct_horses','gate'])
    fields=['position','draw_no','draw_group','win_odds','market_rank','early','late','style','gain','distance','surface','track','going','jockey','trainer','class_no','burden','margin','seconds','code','rest_days','previous_margin','class_change','weight_change']
    coverage=[]
    for c in fields:
        count=int((w[c].notna()&w[c].ne('')).sum()); coverage.append(dict(field=c,valid=count,total=len(w),coverage_pct=round(100*count/len(w),2) if len(w) else None))
    # Missing races cannot be inferred from result rows alone. Check visible numbering gaps only.
    gaps=[]; confirmed_cancelled=[]
    for (day,course),part in quality.reset_index().groupby(['race_date','course']):
        if day not in latest.index.get_level_values('race_date'):continue
        nums=set(part.race_no.astype(int)); missing=sorted(set(range(1,max(nums)+1))-nums)
        day_str=str(day.date())
        unresolved=[]
        for race in missing:
            key=(day_str,course,race)
            if key in CANCELLED:
                confirmed_cancelled.append({'date':day_str,'course':course,'race_no':race,'source':CANCELLED[key]})
            else: unresolved.append(race)
        if unresolved:gaps.append({'date':day_str,'course':course,'missing_race_numbers':unresolved})
    summary=dict(requested_races=200,observed_recent_races=len(latest),eligible_races=int(latest.eligible.sum()),starter_rows=len(w),invalid_key_rows_in_source=invalid_keys,first_date=str(latest.index.get_level_values('race_date').min().date()) if len(latest) else None,last_date=str(latest.index.get_level_values('race_date').max().date()) if len(latest) else None,visible_race_number_gaps=gaps,confirmed_cancelled_races=confirmed_cancelled,audit_version='1.1',structural_gate='PASS' if len(latest)==200 and latest.eligible.all() and not gaps else 'FAIL',official_completeness='UNVERIFIED: reconcile meeting schedule and official starter counts before publication')
    summary['candidate_analyses']=[name for name,_ in specs]
    summary['analyses_without_valid_groups']=sorted(set(summary['candidate_analyses'])-set(groups.analysis))
    result = (summary,latest.reset_index(),pd.DataFrame(coverage),groups)
    return (*result, h, w) if return_context else result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--csv',type=Path); p.add_argument('--before',default=datetime.now(timezone(timedelta(hours=8))).date().isoformat(),help='Exclusive Hong Kong race date cutoff'); p.add_argument('--output',type=Path,default=ROOT/'outputs'/'patreon'/'audit'); a=p.parse_args()
    datetime.strptime(a.before,'%Y-%m-%d')
    raw,source,schema=load(a); print(f'Loaded {len(raw):,} rows ({source})',flush=True)
    summary,races,coverage,groups=audit(raw,a.before); summary.update(source=source,before=a.before,created_utc=datetime.now(timezone.utc).isoformat(),schema=schema)
    out=a.output/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')); out.mkdir(parents=True,exist_ok=False)
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    for name,frame in [('race_quality',races),('field_coverage',coverage),('analysis_samples',groups)]:frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    counts=groups.groupby(['analysis','gate']).size().unstack(fill_value=0).reindex(index=summary['candidate_analyses'],columns=['READY','EXPLORATORY','SUPPRESS'],fill_value=0)
    text=['# Patreon data audit — INTERNAL ONLY','',f"Audit version: {summary['audit_version']}",f"Cutoff (exclusive HK date): {a.before}",f"Structural gate: {summary['structural_gate']}",f"Eligible races: {summary['eligible_races']}/{summary['observed_recent_races']}; starters: {summary['starter_rows']}",summary['official_completeness'],f"Confirmed cancelled races: {len(summary['confirmed_cancelled_races'])}",f"Unresolved numbering gaps: {len(summary['visible_race_number_gaps'])}",f"Withdrawn rows with missing/invalid identity: {int(races.scratch_invalid_horse.sum())}",'','Candidate groups by sample gate:','',counts.to_string(),'','Field coverage:','',coverage.to_string(index=False),'','READY means sample threshold only, not statistical significance or approval to publish. No prediction, betting recommendation or raw horse-level export is generated.']
    (out/'audit_report.txt').write_text('\n'.join(text),encoding='utf-8'); print('\n'.join(text)); print(f'\nSaved audit: {out}',flush=True)
    return 0 if summary['structural_gate']=='PASS' else 2

if __name__=='__main__':
    try: sys.exit(main())
    except Exception as e: print(f'Audit failed: {type(e).__name__}: {e}',file=sys.stderr); sys.exit(1)
