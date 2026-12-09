"""Bilingual chart captions from aggregate data only; no publication action."""
from pathlib import Path
import html
import json
import pandas as pd

# Each pair is (English, Traditional Chinese). No live betting recommendations.
TEXT = {
'draw_course_distance': ('Draw and distance','檔位與途程','Compare relative inside, middle and outside draws within the stated course, surface and distance.','按馬場、跑道及途程分組，內、中、外檔按相對檔位分類。','Draw differences can reflect horse ability, field size and race conditions, rather than an independent draw effect.','檔位差異可能反映馬匹能力、出賽數目及賽事條件，並非獨立檔位效應。'),
'draw_style': ('Draw and early position','檔位與早段走位','Compare early running-position quarters within each relative draw group.','比較各相對檔位組別內的早段走位四分組。','Early position is observed after the race starts; this is retrospective analysis, not a pre-race prediction. Distances are pooled here.','早段走位在開賽後才知道；這是賽後研究，並非賽前預測。本圖合併不同途程。'),
'style_distance': ('Early position and distance','早段走位與途程','Compare the front, second, third and rear quarters at the first recorded running position.','按首次記錄的走位，分為前置、中前置、中後置及後置四組。','Early position is observed in-race and can reflect horse ability and pace; it does not establish a causal advantage.','早段走位屬賽中觀察，亦受馬匹能力及步速影響，不能證明因果優勢。'),
'market': ('Market rank','市場熱門排名','Groups are ranked by final win odds; tied odds can create joint favourites.','按最終獨贏賠率排名；相同賠率可形成並列熱門。','Final odds are retrospective; historical finishing rates do not establish profitability or future chances.','最終賠率屬賽後已知資料；歷史名次比例不能證明盈利能力或未來機會。'),
'market_course': ('Market rank by racecourse','兩個馬場的熱門排名','Compare final win-odds ranks separately for Happy Valley and Sha Tin.','分別比較跑馬地及沙田的最終獨贏賠率排名。','Different fields and race mixes may affect rates; a direct course comparison requires its own uncertainty estimate.','出賽數目及賽事組合可能影響比率；馬場差異須另行估計不確定性。'),
'prior_margin': ('Previous finishing margin','上仗勝負距離','Groups describe the previous recorded start: won, lost by at most one length, or lost by more than one length.','按上一次有紀錄出賽分組：勝出、負一個馬位或以內、負超過一個馬位。','Similar observed rates do not establish statistical equivalence. Class, opposition and market expectations may explain differences.','觀察比率相近不等於統計上等效；班次、對手及市場預期均可能解釋差異。'),
'rest': ('Time between starts','出賽間隔','Groups show days since the previous recorded start, not necessarily days without training.','按距離上一次有紀錄出賽的日數分組，不代表沒有操練的日數。','An association does not establish an optimal rest period; fitness, scheduling and horse quality can confound it.','相關性不能證明最佳休息期；狀態、賽程及馬匹能力可能影響結果。'),
'jockey': ('Jockey outcomes','騎師表現','Each row represents a jockey; counts are rides.','每行代表一位騎師，樣本數為策騎出賽次數。','Market context is not a measure of individual skill; mount quality and other factors are not fully controlled.','市場比較並非個人騎功評級，坐騎質素及其他因素未完全控制。'),
'favourite_draw': ('Favourite outcomes by draw','大熱門與檔位','Only final-odds first favourites are included; compare their relative draws.','只包括按最終獨贏賠率排名第一的熱門馬，並按相對檔位比較。','A single supported group cannot establish a difference between draws.','只有一個合資格組別時，不能推論檔位之間的差異。'),
'burden_distance': ('Relative carried weight','負磅比例','Carried weight divided by recorded body weight, expressed as a percentage; compare within course and distance.','負磅除以紀錄馬匹體重，以百分比表示，按馬場及途程比較。','Handicap weights are related to ability and race conditions. These rates do not establish an optimal weight ratio.','讓磅制度與馬匹能力及賽事條件相關，不能由此推論最佳負磅比例。'),
}
READER = {'reader_draw_heatmap':'draw_course_distance','reader_draw_market_delta':'draw_course_distance','reader_draw_style':'draw_style','reader_running_style':'style_distance','reader_market_course':'market_course','reader_weight_burden':'burden_distance','reader_favourite_draw':'favourite_draw','reader_favourite_failure':'market','reader_previous_margin':'prior_margin','reader_rest':'rest','reader_jockey_index':'jockey'}
HEAT = {'reader_draw_heatmap','reader_draw_style','reader_running_style','reader_market_course','reader_weight_burden','reader_favourite_draw'}
ZH={'HV':'跑馬地','ST':'沙田','TURF':'草地','AWT':'全天候跑道','Inside':'內檔','Middle':'中檔','Outside':'外檔','Front quarter':'前置','Second quarter':'中前置','Third quarter':'中後置','Rear quarter':'後置','Won':'上仗勝出','Lost <=1 length':'上仗負一個馬位或以內','Lost >1 length':'上仗負超過一個馬位','1':'第一熱門','2':'第二熱門','3-4':'第三至四熱門','5-7':'第五至七熱門','8+':'第八熱門或以下'}
EN={'HV':'Happy Valley','ST':'Sha Tin','TURF':'turf','AWT':'all-weather','Won':'won last start','Lost <=1 length':'lost by ≤1 length','Lost >1 length':'lost by >1 length','1':'first favourite','2':'second favourite','3-4':'ranks 3–4','5-7':'ranks 5–7','8+':'ranks 8+'}
def parts(v): return dict(x.split('=',1) for x in str(v).split(' | '))
def group_label(v,zh):
    a=[]
    for k,x in parts(v).items():
        if k=='distance': a.append(f'{float(x):g}'+('米' if zh else 'm'))
        elif k=='rest_band': a.append(x+('日' if zh else ' days'))
        elif k=='burden_band': a.append({'<=11':'≤11%','11-12':'>11–12%','12-13':'>12–13%','13-14':'>13–14%','>14':'>14%'}.get(x,x+'%'))
        else: a.append((ZH if zh else EN).get(x,x))
    return ' · '.join(a)
def fmt(r,zh,metric='rate_pct'):
    v=float(getattr(r,metric)); unit='%' if metric=='rate_pct' else ''
    return f"{group_label(r.group,zh)}：{v:.1f}{unit}（{int(r.starts):,}次出賽）" if zh else f"{group_label(r.group,zh)}: {v:.1f}{unit} (n={int(r.starts):,} starts)"
def find(f,**kw):
    for _,r in f.iterrows():
        p=parts(r.group)
        if all(p.get(k)==v for k,v in kw.items()): return r
    return None
# Predefined comparisons, not a search for the largest effect.
FOCUS={'draw_course_distance': [{'course':'HV','distance':'1200.0','surface':'TURF','draw_group':x} for x in ('Inside','Outside')], 'draw_style':[{'course':'ST','surface':'TURF','draw_group':'Outside','style':x} for x in ('Front quarter','Rear quarter')], 'style_distance':[{'course':'ST','surface':'TURF','distance':'1200.0','style':x} for x in ('Front quarter','Rear quarter')], 'market_course':[{'course':x,'market_group':'1'} for x in ('HV','ST')], 'prior_margin':[{'prior_margin_band':x} for x in ('Won','Lost <=1 length','Lost >1 length')], 'rest':[{'rest_band':x} for x in ('15-28','121+')], 'burden_distance':[{'course':'ST','surface':'TURF','distance':'1200.0','burden_band':x} for x in ('<=11','11-12')], 'favourite_draw':[{'course':'ST','draw_group':'Inside'}], 'market':[{'market_group':'1'},{'market_group':'8+'}]}
def descriptions(stats,s,sp,files,chart_api,zh=False):
    result=[]
    for file in files:
        stem=Path(file).stem
        if stem=='reader_market_surprise':
            g=sp[sp.group.isin(['All','course=HV','course=ST'])] if sp is not None else pd.DataFrame()
            finding='；'.join(f"{('整體' if r.group=='All' else group_label(r.group,True))}：{r.surprise_index:.1f}（{r.races}場）" for _,r in g.iterrows()) if zh else '; '.join(f"{('All races' if r.group=='All' else group_label(r.group,False))}: {r.surprise_index:.1f} ({r.races} races)" for _,r in g.iterrows())
            title='市場爆冷指數' if zh else 'Market Surprise Index'
            guide='指數為入前三名馬匹的最終市場排名百分位的賽事平均值，0至100；越高代表較冷門。橫線為95%描述性區間。' if zh else 'The index is the race-weighted mean market-rank percentile of top-three finishers (0–100). Higher means less fancied; whiskers show descriptive 95% intervals.'
            caveat='這並非爆冷機率；馬場差異須獨立檢驗。' if zh else 'This is not a probability of an upset; course differences need a separate test.'
        else:
            research=stem.startswith('research_'); analysis=stem[len('research_'):].rsplit('_',1)[0] if research else READER.get(stem)
            if analysis not in TEXT: raise ValueError('Missing caption template: '+stem)
            t=TEXT[analysis]; title=t[int(zh)]; guide=t[2+int(zh)]; caveat=t[4+int(zh)]; f=stats[stats.analysis.eq(analysis)].copy()
            if research:
                f['panel']=f.group.map(lambda x:chart_api.panel_name(dict(list(parts(x).items())[:-1])))
                panels=list(f.groupby('panel',sort=True)); panel,f=panels[int(stem.rsplit('_',1)[1])-1]
                if panel: title+=' — '+(group_label(' | '.join(f.group.iloc[0].split(' | ')[:-1]),zh))
                guide+=(' 藍點為實際入前三名率，橫線為95%按賽事抽樣區間，灰線為出賽數目基準，橙色X為歷史市場基準。n為出賽數，r為賽事數。' if zh else ' Blue dots show observed top-three rates, whiskers show 95% race-bootstrap intervals, grey ticks are field-size references and orange crosses are historical market references. n = starts; r = races.')
                if analysis=='jockey':
                    finding=(f'本圖包含{len(f)}位達樣本門檻的騎師。' if zh else f'{len(f)} jockeys meet the sample gate.')
                else:
                    rows=list(f.itertuples(index=False)); finding=('；' if zh else '; ').join(fmt(r,zh) for r in rows)
            elif stem=='reader_draw_market_delta':
                title='檔位表現與市場預期' if zh else 'Beyond the draw'
                guide='每格為實際入前三名率減歷史市場基準（百分點）；正數、青綠代表高於基準，負數、暖色代表低於基準。n為出賽數；—為樣本不足或缺失。' if zh else 'Cells show observed minus historical expected top-three rate in percentage points. Positive/teal means above reference; negative/warm means below. n = starts; — = insufficient or unavailable.'
                valid=f.dropna(subset=['market_difference_low_pp','market_difference_high_pp']); count=int(((valid.market_difference_low_pp<=0)&(valid.market_difference_high_pp>=0)).sum())
                finding=f'{count}/{len(valid)}個有區間的組別，其條件式95%市場差異區間包含零。' if zh else f'{count} of {len(valid)} groups with intervals have conditional 95% market-difference intervals that include zero.'
                caveat='市場基準採用最終獨贏賠率排名；區間未涵蓋基準估計的全部不確定性，亦未作多重比較修正。' if zh else 'The reference uses final win-odds ranks. Intervals omit some reference-estimation uncertainty and are not adjusted for multiple comparisons.'
            elif stem=='reader_jockey_index':
                title='騎師市場表現指數' if zh else 'Jockey market context'
                guide='指數＝實際入前三名次數÷歷史預期次數×100。100為基準；高於100表示高於預期。橫線為條件式95%區間，括號為出賽次數。' if zh else 'Index = actual / historical expected top-three count × 100. 100 is the reference; above 100 means above expected. Whiskers are conditional 95% intervals; brackets contain ride counts.'
                j=f.dropna(subset=['market_index','market_index_low','market_index_high']); n=int(((j.market_index_low<=100)&(j.market_index_high>=100)).sum())
                finding=f'{n}/{len(j)}位具有效區間的騎師，其區間包含100。' if zh else f'{n} of {len(j)} jockeys with valid intervals have intervals including 100.'
            elif stem=='reader_favourite_failure':
                title='大熱門有多常失位？' if zh else 'When favourites miss'
                guide+=(' 橫條為未能跑入前三名的比例，橫線為95%按賽事抽樣區間。n為出賽數。' if zh else ' Bars show the percentage finishing outside the top three; whiskers are 95% race-bootstrap intervals. n = starts.')
                r=find(f,market_group='1'); finding=(f'第一熱門有{100-r.rate_pct:.1f}%未能跑入前三名（{int(r.starts)}次出賽）。' if zh else f'{100-r.rate_pct:.1f}% of first favourites finished outside the top three (n={int(r.starts)} starts).') if r is not None else ('本期未有合資格第一熱門組別。' if zh else 'No supported first-favourite group this period.')
            else:
                if stem in HEAT: guide+=(' 每格為入前三名率；色階越深比率越高，n為出賽數，—為樣本不足或缺失。' if zh else ' Cells show top-three rates; darker shades indicate higher rates. n = starts; — = insufficient or unavailable.')
                else: guide+=(' 橫條越長比率越高，橫線為95%按賽事抽樣區間，菱形為歷史市場基準；n為出賽數。' if zh else ' Longer bars mean higher rates; whiskers are 95% race-bootstrap intervals, diamonds mark historical market references; n = starts.')
                selected=[find(f,**x) for x in FOCUS.get(analysis,[])]; selected=[r for r in selected if r is not None]
                finding=('；' if zh else '; ').join(fmt(r,zh) for r in selected) if selected else (f'本期展示{len(f)}個合資格組別。' if zh else f'{len(f)} supported groups are shown this period.')
        result.append(dict(file=file,title=title,how_to_read=guide,key_finding=finding,interpretation=caveat))
    return result

def write_descriptions(stats,out,s,sp,files,zh_files,chart_api):
    from chart_composite import compose
    for zh,folder,names in [(False,Path(out),files),(True,Path(out)/'zh-Hant',zh_files)]:
        folder.mkdir(parents=True,exist_ok=True); rows=descriptions(stats,s,sp,names,chart_api,zh)
        labels=('讀圖指南','數據重點','如何理解') if zh else ('How to read','Key finding','Interpretation')
        qa=('內部檢查通過' if s.get('structural_gate')=='PASS' else '內部檢查未確認') if zh else ('Internal quality checks passed' if s.get('structural_gate')=='PASS' else 'Internal quality checks not confirmed')
        disclaimer=('草稿。官方賽果完整性尚未獨立核對；統計僅供歷史研究。' if zh else 'Draft. Official completeness has not been independently reconciled; descriptive historical research only.')
        date=f"{s['first_date']} – {s['last_date']} | {s['eligible_races']} races" if not zh else f"{s['first_date']} 至 {s['last_date']}｜{s['eligible_races']}場賽事"
        title='圖表與讀圖說明' if zh else 'Charts and reading guide'; md=[f'# {title}',date,qa,disclaimer]; blocks=[]
        for r in rows:
            compose(folder/r["file"],r,zh)
            cap='\n\n'.join(f'**{label}**：{r[k]}' if zh else f'**{label}:** {r[k]}' for label,k in zip(labels,('how_to_read','key_finding','interpretation')))
            (folder/(Path(r['file']).stem+'.md')).write_text(f"## {r['title']}\n\n{cap}\n\n{date}\n\n{qa}. {disclaimer}\n",encoding='utf-8')
            md.extend([f"## {r['title']}",f"![{r['title']}]({r['file']})",cap]); esc=html.escape
            blocks.append(f'<article><h2>{esc(r["title"])}</h2><img loading="lazy" src="{esc(r["file"],quote=True)}" alt="{esc(r["title"],quote=True)}">'+'</article>')
        (folder/'chart_descriptions.md').write_text('\n\n'.join(md),encoding='utf-8')
        (folder/'chart_descriptions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        (folder/'chart_guide.html').write_text(f'<!doctype html><html lang="{"zh-Hant" if zh else "en"}"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>body{{margin:0;background:#f8f6f0;color:#142c3c;font:16px/1.6 system-ui,sans-serif}}main{{max-width:850px;margin:auto;padding:20px}}article{{background:white;padding:20px;margin:24px 0;border:1px solid #dcded8;border-radius:12px}}img{{width:100%;height:auto}}h2{{line-height:1.25}}strong{{color:#087f78}}small{{color:#526674}}</style><main><h1>{title}</h1><p>{date}<br>{qa}<br><small>{disclaimer}</small></p>{"".join(blocks)}</main></html>',encoding='utf-8')
