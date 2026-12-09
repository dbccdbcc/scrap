"""Deterministic PNG charts, no external assets or publishing."""
import numpy as np
import pandas as pd
from chart_locale import zh_text, localise, chinese_font, source_label

INK='#142c3c'; BLUE='#126b79'; TEAL='#087f78'; GREY='#526674'; PAPER='#f8f6f0'
ORDERS={'market_group':['1','2','3-4','5-7','8+'],'draw_group':['Inside','Middle','Outside'],'style':['Front quarter','Second quarter','Third quarter','Rear quarter'],'prior_margin_band':['Won','Lost <=1 length','Lost >1 length'],'rest_band':['1-14','15-28','29-60','61-120','121+'],'burden_band':['<=11','11-12','12-13','13-14','>14']}
NAMES={'market':'Market rank','market_course':'Market rank by racecourse','draw_course_distance':'Draw and distance','draw_style':'Draw and early position','style_distance':'Early position and distance','jockey':'Jockey outcomes','prior_margin':'Previous finishing margin','rest':'Days since previous recorded start','favourite_draw':'Favourite outcomes by draw','burden_distance':'Carried weight / body weight'}
LABELS={'1':'Favourite','2':'Second favourite','3-4':'Ranks 3–4','5-7':'Ranks 5–7','8+':'Ranks 8+','Front quarter':'Front quarter','Second quarter':'Second quarter','Third quarter':'Third quarter','Rear quarter':'Rear quarter','Won':'Won last start','Lost <=1 length':'Lost by ≤1 length','Lost >1 length':'Lost by >1 length','HV':'Happy Valley','ST':'Sha Tin','TURF':'turf','AWT':'all-weather'}
def check_charts():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:
        raise RuntimeError('Matplotlib import failed. Install matplotlib==3.9.4 with the project Python 3.9, or run --no-charts to save statistics only.') from e

def unpack(group):return dict(x.split('=',1) for x in group.split(' | '))
def label(v):return LABELS.get(str(v),str(v))
def panel_name(d):
    return ' · '.join(label(v) if k!='distance' else f'{float(v):g}m' for k,v in d.items())

def finish(fig,out,name,s,edition,note,lang):
    fig.text(.06,.30/fig.get_figheight(),note,ha='left',va='bottom',fontsize=9,color=GREY,wrap=True)
    fig.text(.06,.10/fig.get_figheight(),f"{s['first_date']} – {s['last_date']}  |  {s['eligible_races']} races",fontsize=9,color=GREY)
    fig.text(.94,.10/fig.get_figheight(),source_label(s),fontsize=7,color=GREY,ha='right')
    localise(fig,lang)
    path=out/name;fig.savefig(path,dpi=160,facecolor=fig.get_facecolor());return path.name

def header(fig,title,sub):
    fig.patch.set_facecolor(PAPER)
    fig.text(.06,1-.22/fig.get_figheight(),'RaceLens HK / Racing Data Insights',fontsize=10,weight='bold',color=TEAL,va='top')
    fig.text(.06,1-.50/fig.get_figheight(),title,fontsize=20,weight='bold',color=INK,va='top')
    fig.text(.06,1-.98/fig.get_figheight(),sub,fontsize=11,color=GREY,va='top')

def make_charts(stats,out,s,sp=None):
    plt=check_charts()
    if stats.empty:return []
    font=chinese_font()
    files=_make_charts(stats,out,s,sp,'en')
    with plt.rc_context({'font.family':font,'axes.unicode_minus':False}):
        zh=_make_charts(stats,out/'zh-Hant',s,sp,'zh')
    from chart_descriptions import write_descriptions
    import sys
    write_descriptions(stats,out,s,sp,files,zh,sys.modules[__name__])
    try:
        from patreon_posts import make_posts
        make_posts(stats,out,s,sp)
    except Exception as exc:
        import warnings
        warnings.warn(f'Charts saved; article generation failed: {exc}',RuntimeWarning)
    return files+['zh-Hant/'+n for n in zh]

def _make_charts(stats,out,s,sp=None,lang='en'):
    plt=check_charts();from matplotlib.colors import Normalize
    
    out.mkdir(parents=True,exist_ok=True);files=[]
    if stats.empty:return files
    def save(fig,name,edition,note):
        try:files.append(finish(fig,out,name,s,edition,note,lang))
        finally:plt.close(fig)
    # Research forest plots, one panel per existing group. Labels parsed only once.
    for name,f in stats.groupby('analysis',sort=False):
        f=f.copy();f['parts']=f.group.map(unpack);f['panel']=f.parts.map(lambda d:panel_name(dict(list(d.items())[:-1])));f['label']=f.parts.map(lambda d:list(d.values())[-1]);dim=list(f.parts.iloc[0])[-1]
        for i,(panel,g) in enumerate(f.groupby('panel',sort=True)):
            order=ORDERS.get(dim);g=g.assign(sort=g.label.map({x:i for i,x in enumerate(order)}) if order else g.label).sort_values('sort');y=np.arange(len(g));height=max(4.1,3.15+.38*len(g));fig,ax=plt.subplots(figsize=(10,height));fig.subplots_adjust(left=.36,right=.89,top=1-1.55/height,bottom=1.65/height)
            header(fig,NAMES.get(name,name),panel or 'Observed top-three finishes and reference rates')
            rate=g.rate_pct.to_numpy();ax.errorbar(rate,y,xerr=[np.maximum(rate-g.ci_low_pct.to_numpy(),0),np.maximum(g.ci_high_pct.to_numpy()-rate,0)],fmt='o',color=BLUE,capsize=3,label='Observed / 95% CI');ax.scatter(g.random_baseline_pct,y,marker='|',s=180,color=GREY,label='Field-size reference')
            if g.market_expected_rate_pct.notna().any():ax.scatter(g.market_expected_rate_pct,y,marker='x',s=45,color='#b36a22',label='Historical market reference')
            ax.set_ylim(-.55,len(g)-.45);ax.set_yticks(y);ax.set_yticklabels([f'{label(v)}  (n={n}, r={r})' for v,n,r in zip(g.label,g.starts,g.races)],fontsize=10);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Top-three finishes (%)');ax.grid(axis='x',alpha=.2);ax.spines[['top','right','left']].set_visible(False)
            for yi,v in zip(y,rate):ax.text(101,yi,f'{v:.1f}%',va='center',fontsize=10,color=INK)
            handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.68/height),ncol=3,fontsize=9,frameon=False)
            save(fig,f'research_{name}_{i+1:02d}.png','RESEARCH','Descriptive intervals; market reference uses final odds.')
    # Editorial reader graphics. Values, intervals and sample counts are read
    # directly from the existing aggregates; no statistical calculations change.
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.ticker import MaxNLocator
    import textwrap
    teal='#087f78'; navy='#102b3b'; coral='#b15b3e'; muted='#526674'
    paper='#f8f6f0'; line='#dcded8'; light='#e5e9e5'; white='#fffdf8'
    seq=LinearSegmentedColormap.from_list('reader_rate',['#f1f1e8','#b9dbd3','#52a89e','#116575','#103849'])
    div=LinearSegmentedColormap.from_list('reader_delta',['#9a452d','#e4b4a0','#f1eee4','#92c9bc','#08746b'])
    def canvas(title,subtitle,section,body_height=3.5):
        h=body_height+2.5;fig=plt.figure(figsize=(8,h),facecolor=paper)
        fig.add_artist(plt.Rectangle((0,1-1.38/h),1,1.38/h,transform=fig.transFigure,color=navy,zorder=-1))
        fig.text(.055,1-.19/h,'RaceLens HK / Racing Data Insights',color='#85d8c7',fontsize=10,weight='bold',va='top')
        fig.text(.85,1-.19/h,section,color='#c4d5d9',fontsize=9,ha='right',va='top')
        fig.text(.055,1-.52/h,title,fontsize=21,weight='bold',color='white',va='top')
        fig.text(.055,1-1.02/h,subtitle,fontsize=10.5,color='#d8e5e4',va='top')
        return fig,h
    def reader_save(fig,h,name,note):
        fig.add_artist(plt.Line2D([.055,.945],[.64/h,.64/h],transform=fig.transFigure,color=line,lw=1))
        fig.text(.055,.59/h,('\n'.join(textwrap.wrap(note,115)) if lang=='en' else zh_text(note)),color=muted,fontsize=8,va='top',linespacing=1.28)
        fig.text(.055,.23/h,source_label(s),fontsize=7.5,color=muted,va='bottom')
        fig.text(.055,.075/h,f"{s['first_date']} — {s['last_date']}  /  {s['eligible_races']} races · {s.get('starter_rows',0):,} starts",fontsize=7.5,color=muted,va='bottom')
        try:
            localise(fig,lang)
            fig.savefig(out/name,dpi=180,facecolor=paper);files.append(name)
        finally:plt.close(fig)
    def ink_for(c):
        r,g,b=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in c[:3]];lum=.2126*r+.7152*g+.0722*b;return '#ffffff' if lum<.20 else '#102331'
    def shortrow(keys,k):
        d=dict(zip(keys,k));course=label(d.get('course',''));surf=d.get('surface');suffix='AWT · ' if surf=='AWT' else 'Turf · ' if surf=='TURF' else ''
        if 'distance' in d:return f"{course}\n{suffix}{float(d['distance']):g}m"
        if 'draw_group' in d:return f"{course}\n{suffix}{d['draw_group']} draw"
        return course
    def heat(name,col,rowkeys,title,subtitle,filename,difference=False):
        f=stats[stats.analysis.eq(name)];lookup={};rows=[]
        for _,r in f.iterrows():
            d=unpack(r.group);k=tuple(d[k] for k in rowkeys)
            if k not in rows:rows.append(k)
            lookup[(k,d[col])]=r
        rows.sort(key=lambda k:tuple(float(v) if key=='distance' else ORDERS[key].index(v) if key in ORDERS else v for key,v in zip(rowkeys,k)))
        cols=ORDERS[col];metric='market_difference_pp' if difference else 'rate_pct'
        def val(k,c):
            r=lookup.get((k,c));return float(r[metric]) if r is not None and pd.notna(r[metric]) else np.nan
        arr=np.array([[val(k,c) for c in cols] for k in rows])
        if arr.size==0 or np.isfinite(arr).sum()<2:return
        # No standalone comparison chart if no row has at least two observed cells.
        if not any(np.isfinite(arr).sum(axis=1)>=2):return
        maxv=np.nanmax(np.abs(arr))
        lim=max(5,5*np.ceil(maxv/5)) if difference else max(40,10*np.ceil(maxv/10))
        norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim) if difference else Normalize(0,lim)
        cmap=div if difference else seq
        fig,h=canvas(title,subtitle,'TRACK / FORM' if name not in ('market_course','favourite_draw') else 'MARKET WATCH',max(2.4,.72*len(rows)+.6))
        ax=fig.add_axes([.275,1.27/h,.67,(.72*len(rows))/h]);ax.set_xlim(0,len(cols));ax.set_ylim(len(rows),0);ax.axis('off')
        for j,c in enumerate(cols):
            txt=label(c).replace(' quarter','\nquarter').replace(' favourite','\nfavourite').replace('<=','≤')
            if name=='burden_distance':txt={'≤11':'≤11%','11-12':'>11–12%','12-13':'>12–13%','13-14':'>13–14%','>14':'>14%'}.get(txt,txt)
            ax.text(j+.5,-.12,txt,ha='center',va='bottom',fontsize=9.5,color=navy,weight='bold',clip_on=False)
        for i,k in enumerate(rows):
            ax.text(-.13,i+.5,shortrow(rowkeys,k),ha='right',va='center',fontsize=10,color=navy,weight='medium',clip_on=False)
            for j,c in enumerate(cols):
                v=arr[i,j];r=lookup.get((k,c));color=cmap(norm(v)) if np.isfinite(v) else light
                ax.add_patch(FancyBboxPatch((j+.035,i+.045),.93,.91,boxstyle='round,pad=0,rounding_size=.055',linewidth=0,facecolor=color))
                fg=ink_for(color) if np.isfinite(v) else muted
                ax.text(j+.5,i+.39,(f'{v:+.1f}' if difference else f'{v:.1f}%') if np.isfinite(v) else '—',ha='center',va='center',fontsize=14,weight='bold',color=fg)
                if np.isfinite(v):
                    small=f'n={int(r.starts)}'
                    if difference and pd.notna(r.market_difference_low_pp) and pd.notna(r.market_difference_high_pp):
                        small+=' · CI*' if r.market_difference_low_pp>0 or r.market_difference_high_pp<0 else ''
                    ax.text(j+.5,i+.68,small,ha='center',va='center',fontsize=8.5,color=fg)
        cax=fig.add_axes([.55,.95/h,.395,.10/h]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[-lim,0,lim] if difference else [0,lim/2,lim]);cb.outline.set_visible(False);cb.ax.tick_params(labelsize=8,length=0,pad=2,colors=muted)
        fig.text(.055,.98/h,'Actual − expected (pp)' if difference else 'Top-three rate (%)',fontsize=9,color=muted,va='center')
        note=('* = conditional 95% interval excludes zero (unadjusted); not a causal effect. n = starts; — = insufficient sample / unavailable.' if difference else 'n = starts; — = insufficient sample / unavailable. Descriptive rates, not predictions. See research charts for 95% intervals.')
        reader_save(fig,h,filename,note)
    heat('draw_course_distance','draw_group',['course','surface','distance'],'Does the draw matter?','Observed top-three rate by relative starting gate','reader_draw_heatmap.png')
    heat('draw_course_distance','draw_group',['course','surface','distance'],'Beyond the draw','Observed minus historical market reference · percentage points','reader_draw_market_delta.png',True)
    heat('draw_style','style',['course','surface','draw_group'],'Draw × early position','Observed top-three rate by draw and in-race position','reader_draw_style.png')
    heat('style_distance','style',['course','surface','distance'],'Does early position matter?','Top-three rate by observed early position · not a pre-race feature','reader_running_style.png')
    heat('market_course','market_group',['course'],'How the market performs','Observed top-three rate by final win-odds rank','reader_market_course.png')
    heat('burden_distance','burden_band',['course','surface','distance'],'The weight question','Top-three rate by carried / body weight','reader_weight_burden.png')
    heat('favourite_draw','draw_group',['course'],'Favourites and the draw','Top-three rate among final-odds favourites','reader_favourite_draw.png')
    def bars(name,title,sub,filename,failure=False):
        g=stats[stats.analysis.eq(name)].copy()
        if g.empty:return
        d=list(unpack(g.group.iloc[0]))[-1];g['label']=g.group.map(lambda v:unpack(v)[d]);g['sort']=g.label.map({x:i for i,x in enumerate(ORDERS[d])});g=g.sort_values('sort')
        v=(100-g.rate_pct if failure else g.rate_pct).to_numpy();lo=(100-g.ci_high_pct if failure else g.ci_low_pct).to_numpy();hi=(100-g.ci_low_pct if failure else g.ci_high_pct).to_numpy();ref=(100-g.market_expected_rate_pct if failure else g.market_expected_rate_pct).to_numpy();y=np.arange(len(g));
        fig,h=canvas(title,sub,'MARKET WATCH' if failure else 'FORM INTELLIGENCE',max(2.8,.62*len(g)+.65));
        focus={'market':'1','prior_margin':'Lost <=1 length','rest':'15-28'}.get(name);idx=np.flatnonzero(g.label.to_numpy()==focus)
        if len(idx):
            k=idx[0];fig.text(.055,1-1.68/h,f'{v[k]:.1f}%',fontsize=29,weight='bold',color=teal,va='top');fig.text(.30,1-1.76/h,{'market':'of first favourites missed the top three','prior_margin':'top-three rate after a narrow defeat','rest':'top-three rate after a 15–28 day interval'}[name],fontsize=11,weight='medium',color=navy,va='top')
        ax=fig.add_axes([.32,1.05/h,.50,(.62*len(g))/h],facecolor=paper)
        ax.barh(y,[100]*len(y),color=light,height=.50,zorder=1);ax.barh(y,v,color=teal,height=.50,zorder=2)
        ax.errorbar(v,y,xerr=[np.maximum(v-lo,0),np.maximum(hi-v,0)],fmt='none',color=navy,capsize=3,lw=1.3,zorder=3)
        if not failure:ax.scatter(ref,y,marker='D',s=24,color=coral,edgecolors=white,linewidths=.5,zorder=4)
        ax.set_xlim(0,100);ax.set_ylim(len(y)-.45,-.55);ax.set_yticks(y,[label(x) for x in g.label],fontsize=10,color=navy);ax.tick_params(axis='y',length=0,pad=9);ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'],fontsize=8,color=muted);ax.tick_params(axis='x',length=0);ax.spines[:].set_visible(False)
        for yy,rate,n in zip(y,v,g.starts):
            ax.text(1.035,yy-.09,f'{rate:.1f}%',transform=ax.get_yaxis_transform(),fontsize=14,weight='bold',color=navy,va='center');ax.text(1.035,yy+.17,f'n={n:,}',transform=ax.get_yaxis_transform(),fontsize=8,color=muted,va='center')
        note='Whiskers: descriptive 95% race-bootstrap intervals.'+('' if failure else ' Diamond: historical market reference.')+' n = starts; not predictions.'
        reader_save(fig,h,filename,note)
    bars('market','When favourites miss','Outside the top three · final win-odds rank','reader_favourite_failure.png',True)
    bars('prior_margin','Beyond the last-start winner','Top-three finishes at the next recorded start','reader_previous_margin.png')
    bars('rest','Time between starts','Top-three rate by days since the previous recorded start','reader_rest.png')
    j=stats[stats.analysis.eq('jockey')].copy()
    if len(j) and j.market_index.notna().any():
        j=j.sort_values('group');y=np.arange(len(j));v=j.market_index.to_numpy();lo=j.market_index_low.to_numpy();hi=j.market_index_high.to_numpy();valid=np.isfinite(v)&np.isfinite(lo)&np.isfinite(hi)
        fig,h=canvas('Jockey market context','Actual / expected top-three count × 100 · alphabetical order','MARKET WATCH',.36*len(j)+.55)
        ax=fig.add_axes([.29,1.1/h,.53,.36*len(j)/h],facecolor=paper);ax.axvline(100,ls='--',lw=1.5,color=muted,zorder=1)
        for yy in y:
            if yy%2==0:ax.axhspan(yy-.5,yy+.5,color='#eeeee7',zorder=0)
        ax.errorbar(v[valid],y[valid],xerr=[np.maximum(v[valid]-lo[valid],0),np.maximum(hi[valid]-v[valid],0)],fmt='o',color=teal,capsize=3,ms=5,lw=1.5)
        xmax=max(150,np.ceil(np.nanmax(np.r_[v,hi])/25)*25);ax.set_xlim(0,xmax);ax.set_ylim(len(y)-.45,-.55);ax.set_yticks(y,[f"{unpack(g)['jockey']}  ({n})" for g,n in zip(j.group,j.starts)],fontsize=9,color=navy);ax.tick_params(length=0,pad=6);ax.spines[:].set_visible(False);ax.xaxis.set_major_locator(MaxNLocator(6));ax.grid(axis='x',color=line,alpha=.7);ax.set_axisbelow(True)
        for yy,x in zip(y,v):ax.text(1.04,yy,f'{x:.1f}' if np.isfinite(x) else '—',transform=ax.get_yaxis_transform(),va='center',fontsize=11,weight='bold',color=navy)
        reader_save(fig,h,'reader_jockey_index.png','100 = historical market reference. Conditional 95% intervals; not individual skill. Counts in brackets = starts.')
    if sp is not None and len(sp):
        g=sp[~sp.group.str.contains('distance=')];fig,h=canvas('Market surprise','Average market-rank percentile of top-three finishers','MARKET WATCH',2.9)
        overall=g[g.group.eq('All')]
        if len(overall):
            fig.text(.055,1-1.68/h,f'{overall.surprise_index.iloc[0]:.1f}',fontsize=29,weight='bold',color=teal,va='top');fig.text(.30,1-1.76/h,'overall index / 100',fontsize=11,weight='medium',color=navy,va='top')
        ax=fig.add_axes([.27,1.08/h,.55,1.85/h],facecolor=paper);y=np.arange(len(g));v=g.surprise_index.to_numpy();ax.barh(y,[100]*len(y),height=.46,color=light);ax.barh(y,v,height=.46,color=teal);ax.errorbar(v,y,xerr=[np.maximum(v-g.ci_low.to_numpy(),0),np.maximum(g.ci_high.to_numpy()-v,0)],fmt='none',capsize=3,color=navy);ax.set_xlim(0,100);ax.set_ylim(len(y)-.45,-.55);ax.set_yticks(y,[panel_name(unpack(x)) if x!='All' else 'All races' for x in g.group],fontsize=10,color=navy);ax.set_xticks([0,25,50,75,100]);ax.tick_params(length=0,labelsize=9);ax.spines[:].set_visible(False)
        for yy,x,n in zip(y,v,g.races):ax.text(1.04,yy-.09,f'{x:.1f}',transform=ax.get_yaxis_transform(),va='center',fontsize=14,weight='bold',color=navy);ax.text(1.04,yy+.17,f'{n} races',transform=ax.get_yaxis_transform(),va='center',fontsize=8,color=muted)
        reader_save(fig,h,'reader_market_surprise.png','Higher = less-fancied finishers. Each race weighted equally; descriptive 95% race-bootstrap intervals. Final odds only.')
    return files
