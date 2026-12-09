"""Independent historical analytics. Read only; all reports remain internal drafts."""
import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from patreon_data_audit import ROOT, audit, load
from patreon_charts import make_charts, check_charts
from patreon_insights import make_insights

VERSION = '1.1'
SPECS = {
    'market': ['market_group'], 'market_course': ['course','market_group'],
    'draw_course_distance': ['course','surface','distance','draw_group'],
    'draw_style': ['course','surface','draw_group','style'],
    'style_distance': ['course','surface','distance','style'], 'jockey': ['jockey'],
    'prior_margin': ['prior_margin_band'], 'rest': ['rest_band'],
    'favourite_draw': ['course','draw_group'],
    'burden_distance': ['course','surface','distance','burden_band'],
}
TITLES = {'market':'Market rank','market_course':'Market rank by course','draw_course_distance':'Draw by course and distance','draw_style':'Draw and early running position','style_distance':'Early running position by distance','jockey':'Jockey outcomes (market context)','prior_margin':'Previous finishing margin','rest':'Days since previous recorded start','favourite_draw':'Favourite outcomes by draw','burden_distance':'Carried weight / body weight by distance'}

def bootstrap(part, rng, reps=2000):
    g=part.groupby('race_id').agg(n=('top3','size'),hits=('top3','sum'),expected=('field_baseline','sum'))
    a=g.to_numpy(float); idx=rng.integers(0,len(a),size=(reps,len(a)))
    totals=a[idx].sum(axis=1); rate=totals[:,1]/totals[:,0]; delta=(totals[:,1]-totals[:,2])/totals[:,0]
    return (*np.quantile(rate,[.025,.975]), *np.quantile(delta,[.025,.975]))

def market_interval(part,rng,reps):
    # Conditional on fitted historical reference; does not include reference estimation uncertainty.
    a=part.groupby('race_id').agg(n=('top3','size'),hits=('top3','sum'),expected=('market_expected','sum')).to_numpy(float)
    totals=a[rng.integers(0,len(a),size=(reps,len(a)))].sum(axis=1)
    delta=100*(totals[:,1]-totals[:,2])/totals[:,0]
    ratio=np.divide(100*totals[:,1],totals[:,2],out=np.full(reps,np.nan),where=totals[:,2]>0)
    ci=np.quantile(ratio,[.025,.975]) if np.isfinite(ratio).all() else [np.nan,np.nan]
    return (*np.quantile(delta,[.025,.975]),*ci)

def market_features(d):
    d=d.copy();d['field_band']=pd.cut(d.field_size,[0,8,10,12,14,100],labels=['4-8','9-10','11-12','13-14','15+']).astype(object)
    return d

def reference_tables(prior):
    tables=[]
    for keys in [['market_group','field_band'],['market_group']]:
        g=prior.dropna(subset=keys).groupby(keys,observed=True).agg(n=('top3','size'),races=('race_id','nunique'),p=('top3','mean')).reset_index()
        tables.append(g[(g.n>=100)&(g.races>=30)])
    return tables

def apply_reference(w,tables):
    x=market_features(w)
    for keys,g,suffix in zip([['market_group','field_band'],['market_group']],tables,['cell','rank']):
        x=x.merge(g[keys+['p','n','races']].rename(columns={c:c+'_'+suffix for c in ['p','n','races']}),on=keys,how='left',validate='many_to_one')
    x['market_expected']=x.p_cell.combine_first(x.p_rank)
    x['market_reference_level']=np.select([x.p_cell.notna(),x.p_rank.notna()],['rank_field','rank_only'],default='unsupported')
    x['market_reference_n']=x.n_cell.combine_first(x.n_rank)
    x['market_reference_races']=x.races_cell.combine_first(x.races_rank)
    return x

def holdout(prior):
    dates=sorted(prior.race_date.unique())
    if len(dates)<10:return {'status':'insufficient historical dates'}
    split=pd.Timestamp(dates[int(len(dates)*.8)])
    train=prior[prior.race_date.lt(split)];test=prior[prior.race_date.ge(split)]
    if train.race_id.nunique()<30 or test.race_id.nunique()<20:return {'status':'insufficient historical races'}
    x=apply_reference(test,reference_tables(train)); result={'status':'descriptive temporal holdout','test_start':str(split.date()),'train_races':int(train.race_id.nunique()),'test_races':int(test.race_id.nunique()),'test_starts':len(x),'levels':{}}
    for level in ['rank_field','rank_only','all_supported']:
        z=x[x.market_expected.notna()] if level=='all_supported' else x[x.market_reference_level.eq(level)]
        result['levels'][level]={'starts':len(z),'brier':float(((z.top3-z.market_expected)**2).mean()) if len(z) else None,'observed_rate_pct':float(100*z.top3.mean()) if len(z) else None,'expected_rate_pct':float(100*z.market_expected.mean()) if len(z) else None}
    return result

def market_baseline(h,w):
    first=w.race_date.min()
    prior=market_features(h[h.race_date.lt(first)&h.race_date.ge(first-pd.Timedelta(days=1095))]).dropna(subset=['market_group','field_band'])
    tables=reference_tables(prior);x=apply_reference(w,tables)
    return x, {'historical_starts':len(prior),'historical_races':int(prior.race_id.nunique()),'supported_cells':len(tables[0]),'supported_rank_bands':len(tables[1]),'lookback_days':1095,'cutoff_exclusive':str(first.date()),'coverage_pct':round(100*x.market_expected.notna().mean(),2),'reference_levels':{k:int(v) for k,v in x.market_reference_level.value_counts().items()},'holdout':holdout(prior)}

def calculate(h,w,reps=2000):
    w,meta=market_baseline(h,w)
    w['field_baseline']=w.groupby('race_id').top3.transform('sum')/w.field_size
    rng=np.random.default_rng(20261208);rows=[]
    for name,cols in SPECS.items():
        sub=w[w.market_rank.eq(1)] if name=='favourite_draw' else w
        sub=sub.dropna(subset=cols)
        for c in cols:sub=sub[sub[c].ne('')]
        for vals,part in sub.groupby(cols,observed=True,sort=True):
            vals=vals if isinstance(vals,tuple) else (vals,)
            n=len(part);races=part.race_id.nunique()
            if n<60 or races<20:continue
            lo,hi,dl,dh=bootstrap(part,rng,reps);hits=int(part.top3.sum());rate=hits/n;base=part.field_baseline.mean()
            e=part.market_expected;exp=float(e.sum()) if e.notna().all() else np.nan
            mdlo,mdhi,jlo,jhi=market_interval(part,rng,reps) if e.notna().all() else [np.nan]*4
            row=dict(analysis=name,group=' | '.join(f'{c}={v}' for c,v in zip(cols,vals)),starts=n,races=races,distinct_horses=part.code.nunique(),top3=hits,rate_pct=100*rate,ci_low_pct=100*lo,ci_high_pct=100*hi,random_baseline_pct=100*base,delta_pp=100*(rate-base),delta_low_pp=100*dl,delta_high_pp=100*dh,market_reference_coverage_pct=100*e.notna().mean(),market_expected_top3=exp,market_expected_rate_pct=100*exp/n,market_difference_pp=100*(hits-exp)/n,market_difference_low_pp=mdlo,market_difference_high_pp=mdhi,market_cell_starts=int(part.market_reference_level.eq('rank_field').sum()),market_fallback_starts=int(part.market_reference_level.eq('rank_only').sum()),market_unsupported_starts=int(e.isna().sum()),market_index=100*hits/exp if exp>0 else np.nan,market_index_low=jlo,market_index_high=jhi)
            rows.append(row)
    return pd.DataFrame(rows),meta

def surprise(w,reps=2000):
    # Per-race mean percentile of top-three market ranks; dead heats included.
    p=w.copy();p['rank_pct']=100*(p.market_rank-1)/(p.field_size-1)
    rows=[]
    for rid,g in p.groupby('race_id'):
        if g.market_rank.isna().any() or g.top3.sum()==0:continue
        rows.append(dict(course=g.course.iloc[0],surface=g.surface.iloc[0],distance=g.distance.iloc[0],score=g.loc[g.top3.eq(1),'rank_pct'].mean()))
    d=pd.DataFrame(rows,columns=['course','surface','distance','score']);result=[];rng=np.random.default_rng(17)
    for keys in [[],['course'],['course','surface','distance']]:
        groups=[('All',d)] if not keys else d.dropna(subset=keys).groupby(keys)
        for key,g in groups:
            if len(g)<20:continue
            a=g.score.to_numpy();ci=np.quantile(a[rng.integers(0,len(a),size=(reps,len(a)))].mean(axis=1),[.025,.975]);label='All' if not keys else ' | '.join(f'{k}={v}' for k,v in zip(keys,key if isinstance(key,tuple) else (key,)))
            result.append(dict(group=label,races=len(a),surprise_index=a.mean(),ci_low=ci[0],ci_high=ci[1]))
    return pd.DataFrame(result)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--csv',type=Path);p.add_argument('--before',default=datetime.now(timezone(timedelta(hours=8))).date().isoformat());p.add_argument('--output',type=Path,default=ROOT/'outputs'/'patreon'/'analytics');p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--no-charts',action='store_true');p.add_argument('--render-existing',type=Path,help='Render previously saved aggregate folder; no DB or recalculation');a=p.parse_args()
    datetime.strptime(a.before,'%Y-%m-%d');
    if a.bootstrap<200:p.error('--bootstrap must be at least 200')
    if not a.no_charts:check_charts()
    if a.render_existing:
        if a.no_charts:p.error('--render-existing requires charts')
        src=a.render_existing;s=json.loads((src/'analytics_summary.json').read_text(encoding='utf-8-sig'));stats=pd.read_csv(src/'aggregate_statistics.csv');out=src/('chart_preview_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir();sp_path=src/'market_surprise.csv';sp=pd.read_csv(sp_path) if sp_path.exists() and sp_path.stat().st_size>10 else None;make_charts(stats,out,s,sp);print(f'Rendered existing aggregates only: {out}');return 0
    raw,source,schema=load(a);print(f'Loaded {len(raw):,} rows ({source})',flush=True)
    s,r,c,g,h,w=audit(raw,a.before,return_context=True)
    out=a.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
    s.update(source=source,before=a.before,analytics_version=VERSION,publication_status='INTERNAL_DRAFT_ONLY',bootstrap_replicates=a.bootstrap)
    if s['structural_gate']!='PASS':
        (out/'analytics_summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8');r.to_csv(out/'race_quality.csv',index=False);print(f'Structural gate FAIL. No analytical charts generated. {out}');return 2
    stats,meta=calculate(h,w,a.bootstrap);sp=surprise(w,a.bootstrap);print(f'Calculated {len(stats)} supported groups',flush=True)
    stats.to_csv(out/'aggregate_statistics.csv',index=False,encoding='utf-8-sig',float_format='%.4f');c.to_csv(out/'field_coverage.csv',index=False,encoding='utf-8-sig');g.to_csv(out/'analysis_samples.csv',index=False,encoding='utf-8-sig');sp.to_csv(out/'market_surprise.csv',index=False,encoding='utf-8-sig',float_format='%.4f')
    s.update(market_reference=meta,supported_groups=len(stats),top3_finishes=int(w.top3.sum()),chart_status='NOT_REQUESTED' if a.no_charts else 'PENDING',chart_files=[],race_level_bootstrap='Descriptive race-cluster intervals; market intervals conditional on fitted reference; repeated horses and meetings not fully accounted for.',source_limit='Official schedule and starter counts unverified; no publication approval. Prior-run history may omit excluded races.')
    (out/'analytics_summary.json').write_text(json.dumps(s,indent=2,allow_nan=False),encoding='utf-8')
    make_insights(stats,s,out,sp)
    lines=['# Historical racing analytics — INTERNAL DRAFT ONLY','',f"Window: {s['first_date']} to {s['last_date']}; {s['eligible_races']} races; {len(w)} starts; {int(w.top3.sum())} top-three finishes.",s['official_completeness'],'','Groups require 60 starts and 20 races. Final odds and observed early positions are retrospective. Market references use rank/field or rank-only fallback, not all confounders. Intervals conditional on historical reference, descriptive, not simultaneous.','']
    for name in SPECS:
        f=stats[stats.analysis.eq(name)] if not stats.empty else stats
        lines += [f'## {TITLES[name]}','',f.to_string(index=False,columns=['group','starts','races','top3','rate_pct','ci_low_pct','ci_high_pct','market_expected_rate_pct','market_difference_pp','market_difference_low_pp','market_difference_high_pp','market_fallback_starts'],float_format=lambda x:f'{x:.2f}') if len(f) else 'No qualifying groups.','']
    (out/'analytics_report.txt').write_text('\n'.join(lines),encoding='utf-8')
    if not a.no_charts:
        try:s['chart_files']=make_charts(stats,out,s,sp);s['chart_status']='COMPLETE'
        except Exception as e:
            s['chart_status']='FAILED';s['chart_error']=f'{type(e).__name__}: {e}';(out/'analytics_summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8');print(f'Statistics saved at {out}; charts failed: {e}',file=sys.stderr);return 3
    (out/'analytics_summary.json').write_text(json.dumps(s,indent=2,allow_nan=False),encoding='utf-8')
    try:
        from patreon_chatgpt_report import export_report
        export_report(out)
    except Exception as e:
        print(f'Analytics saved; ChatGPT report export failed: {e}',file=sys.stderr)
        return 4
    print(f'Saved internal analytics: {out}',flush=True);return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print(f'Analytics failed: {type(e).__name__}: {e}',file=sys.stderr);sys.exit(1)
