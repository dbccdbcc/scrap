"""Local bilingual article packs from the same historical chart inputs. No publishing."""
import argparse
import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
from chart_composite import font, wrap, PAPER, INK, TEAL, MUTED, RESAMPLE
from chart_descriptions import descriptions

# Stable topic order, not a ranking of apparent effects. Only existing reader panels qualify.
TOPICS = [
 ('form_draw', '上仗往績與檔位：三個角度看入位表現', 'Form and draw: three perspectives on top-three finishes', '上仗成績、起步檔位與市場預期，是否描述了同一件事？今次從三個角度比較實際入前三名率。', 'Do previous form, starting gates and market expectations tell the same story? We examine three perspectives on observed top-three finishes.', ['reader_previous_margin','reader_draw_heatmap','reader_draw_market_delta']),
 ('jockey', '騎師表現：入位率以外，還可以看甚麼？', 'Jockey outcomes: looking beyond raw top-three rates', '單看騎師入位率，容易忽略坐騎本身的市場預期。這次以實際入位次數和歷史預期作比較。', 'Raw jockey finishing rates can obscure differences in market expectations for their mounts. We compare observed top-three counts with historical expectations.', ['reader_jockey_index']),
 ('market', '熱門馬與冷門賽果：市場表現透視', 'Favourites and surprise: a closer look at the market', '熱門馬並非每次都能入位。我們以最終獨贏賠率排名觀察各組別的實際表現，再比較兩個馬場的市場爆冷指數。', 'Favourites do not always finish in the top three. We examine outcomes by final win-odds rank and compare the descriptive surprise index across racecourses.', ['reader_favourite_failure','reader_market_course','reader_market_surprise']),
 ('running_style', '早段走位與檔位：賽事形態透視', 'Early running position and draw: race shape in context', '同一個檔位的馬匹，在賽事早段可以採取不同走位。今次研究實際早段走位與最終名次的關係，而非預測開賽前的走位。', 'Horses starting from similar gates can occupy different early positions. We examine observed in-race positions and finishing outcomes, not pre-race predictions of position.', ['reader_running_style','reader_draw_style']),
 ('weight', '負磅與馬匹體重：比例有何關係？', 'Carried weight relative to body weight', '相同負磅對不同體重的馬匹，所佔比例並不相同。我們按場地和途程比較負磅與體重比例組別的入前三名率。', 'The same carried weight represents a different share of body weight for different horses. We compare top-three rates by relative weight, course and distance.', ['reader_weight_burden']),
 ('rest', '出賽間隔：相隔多久再出賽？', 'Time between recorded starts', '馬匹並非每次都以相同間隔出賽。我們比較距離上一次有紀錄出賽的日數與實際入前三名率。', 'Horses return to racing at different intervals. We compare observed top-three rates by days since the previous recorded start.', ['reader_rest']),
]

def write_text(path,text):
    path.write_text(text,encoding='utf-8-sig')

def make_panel(width, blocks, zh, dark=False):
    margin=round(width*.055); scale=width/1440
    # Use the original chart typefaces. Wrap all text; no data rendered by an image model.
    dummy=ImageDraw.Draw(Image.new('RGB',(1,1))); rows=[]; y=round(44*scale)
    for kind, text in blocks:
        size={'brand':32,'title':54,'heading':40,'body':37,'foot':30}[kind]
        f=font(max(12,round(size*scale)),zh,kind in ('brand','title','heading'))
        line_h=round(size*1.48*scale)
        lines=[]
        for p in text.split('\n'):
            lines.extend(wrap(dummy,p,f,width-2*margin,zh) or [''])
        rows.append((y,f,line_h,lines,kind)); y+=line_h*len(lines)+round(23*scale)
    im=Image.new('RGB',(width,y+round(20*scale)), '#102b3b' if dark else PAPER); d=ImageDraw.Draw(im)
    for y,f,line_h,lines,kind in rows:
        c=('#85d8c7' if kind=='brand' else '#ffffff') if dark else TEAL if kind in ('heading','brand') else MUTED if kind=='foot' else INK
        for line in lines: d.text((margin,y),line,font=f,fill=c); y+=line_h
    return im

def poster(folder,title,intro,window,sections,end,zh):
    width=1440
    parts=[make_panel(width,[('brand','RaceLens HK｜賽馬數據透視' if zh else 'RaceLens HK | Racing Data Insights'),('title',title),('foot',window)],zh,True),make_panel(width,[('body',intro)],zh)]
    for heading,body,name in sections:
        parts.append(make_panel(width,[('heading',heading),('body',body)],zh))
        with Image.open(folder/name) as src:
            im=src.convert('RGB')
        if im.width!=width: im=im.resize((width,round(im.height*width/im.width)),RESAMPLE.LANCZOS)
        parts.append(im)
    parts.append(make_panel(width,[('foot',end),('brand','patreon.com/RaceLensHK')],zh))
    out=Image.new('RGB',(width,sum(i.height for i in parts)),PAPER); y=0
    for im in parts: out.paste(im,(0,y)); y+=im.height
    out.save(folder/'full_post.png',dpi=(180,180),optimize=True)

STYLE='body{margin:0;background:#f8f6f0;color:#142c3c;font:17px/1.7 system-ui,sans-serif}main{max-width:860px;margin:auto;padding:22px}h1,h2{line-height:1.35}h2{color:#087f78}img{width:100%;height:auto}a{color:#087f78}small{color:#526674}article{margin:30px 0}pre{white-space:pre-wrap}'

def article_body(cap,stats,zh):
    stem=Path(cap['file']).stem
    finding=cap['key_finding']
    if stem=='reader_jockey_index':
        j=stats[stats.analysis.eq('jockey')].dropna(subset=['market_index','market_index_low','market_index_high'])
        n=len(j); k=int(((j.market_index_low<=100)&(j.market_index_high>=100)).sum())
        finding=(f'以100作為歷史市場基準，指數110代表實際入位次數比預期多10%。本期{n}位具有效區間的騎師中，{k}位的條件式95%區間包含100。即使點估計高於或低於100，亦不宜單憑指數判斷個人騎功。' if zh else f'The historical market reference is 100; an index of 110 means 10% more top-three finishes than expected. Of {n} jockeys with valid intervals, {k} have conditional 95% intervals including 100. Point estimates alone are not a measure of riding skill.')
    elif stem=='reader_draw_market_delta':
        g=stats[stats.analysis.eq('draw_course_distance')].dropna(subset=['market_difference_low_pp','market_difference_high_pp'])
        n=len(g); k=int(((g.market_difference_low_pp<=0)&(g.market_difference_high_pp>=0)).sum())
        finding=(f'將實際入位率減去歷史市場預期後，{n}個具有效區間的檔位組別中，有{k}個的條件式95%區間包含零。表面上的入位率差異，不一定代表超越市場預期。' if zh else f'After subtracting historical market expectations from observed top-three rates, {k} of {n} draw groups with valid conditional 95% intervals include zero. A raw difference in finishing rates need not imply performance beyond market expectations.')
    elif stem=='reader_market_surprise':
        finding+=('。此指數介乎0至100，數值越高表示入位馬匹的平均市場排名較冷門，並非爆冷機率。' if zh else '. The index ranges from 0 to 100; higher means top-three finishers were less fancied on average, not that an upset was more probable.')
    if not finding.endswith(('。','.','！','!','？','?')): finding+=('。' if zh else '.')
    return finding+'\n\n'+cap['interpretation']

def make_posts(stats,out,s,sp=None):
    out=Path(out)
    if s.get('structural_gate')!='PASS': raise ValueError('Structural gate did not pass; no article packs created.')
    if stats.empty: return []
    root=out/'posts'
    if root.exists(): root=out/('posts_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    root.mkdir(exist_ok=False)
    report=[]; esc=html.escape
    for zh,lang in [(True,'zh-Hant'),(False,'en')]:
        source=out/'zh-Hant' if zh else out
        dest=root/lang;dest.mkdir(exist_ok=True)
        window=(f"統計期間：{s['first_date']} 至 {s['last_date']}｜{s['eligible_races']}場賽事｜{s['starter_rows']:,}次出賽" if zh else f"Study window: {s['first_date']} to {s['last_date']} | {s['eligible_races']} races | {s['starter_rows']:,} starts")
        end=('數據來源：本地歷史賽果資料庫。尚未逐場獨立核對官方賽果。以上為描述性統計，並不證明因果關係、盈利能力或未來表現。\n用數據，重新看賽馬。' if zh else 'Source: local historical race-results database. Official results have not been independently reconciled race by race. These descriptive statistics do not establish causation, profitability or future performance.\nSee racing through a different lens.')
        links=[]
        for no,(slug,tz,te,iz,ie,stems) in enumerate(TOPICS,1):
            names=[x+'.png' for x in stems if (source/(x+'.png')).is_file() and (x!='reader_market_surprise' or (sp is not None and not sp.empty))]
            if not names: continue
            captions=descriptions(stats,s,sp,names,None,zh)
            title=('【賽馬數據研究】'+tz if zh else 'Racing analytics | '+te)
            intro=iz if zh else ie
            folder=dest/f'{no:02d}_{slug}';folder.mkdir(exist_ok=True)
            sections=[]
            for j,cap in enumerate(captions,1):
                filename=f'{j:02d}_{cap["file"]}'
                shutil.copy2(source/cap['file'],folder/filename)
                heading=f'{j:02d}｜{cap["title"]}' if zh else f'{j:02d} | {cap["title"]}'
                body=article_body(cap,stats,zh)
                sections.append((heading,body,filename))
            write_text(folder/'title.txt',title+'\n')
            write_text(folder/'post.txt','\n\n'.join(['RaceLens HK｜賽馬數據透視' if zh else 'RaceLens HK | Racing Data Insights',intro,window]+[p for h,b,n in sections for p in (h,b,('[在此插入圖片：' if zh else '[Insert image: ')+n+']')]+[end])+'\n')
            write_text(folder/'image_post_text.txt',intro+'\n\n'+window+'\n\n'+end+'\n')
            tags='RaceLens HK, 香港賽馬, 賽馬數據, 數據分析' if zh else 'RaceLens HK, Hong Kong racing, Racing analytics, Data analysis'
            write_text(folder/'tags.txt',tags+'\n')
            body=''.join('<article><h2>'+esc(h)+'</h2><p>'+esc(b).replace('\n','<br>')+'</p><img src="'+esc(n,quote=True)+'" alt="'+esc(h,quote=True)+'"></article>' for h,b,n in sections)
            (folder/'preview.html').write_text(f'<!doctype html><html lang="{lang}"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title><style>{STYLE}</style><main><h1>{esc(title)}</h1><p>{esc(intro)}</p><p>{esc(window)}</p>{body}<small>{esc(end).replace(chr(10),"<br>")}</small><p><a href="full_post.png">{"完整圖片版" if zh else "Full image"}</a> · <a href="post.txt">{"文章文字" if zh else "Post text"}</a></p></main>',encoding='utf-8')
            poster(folder,title,intro,window,sections,end,zh)
            links.append(f'<li><a href="{folder.name}/preview.html">{esc(title)}</a></li>')
            report.append({'language':lang,'topic':slug,'folder':str(folder.relative_to(out)),'charts':names,'title':title})
        (dest/'index.html').write_text(f'<!doctype html><html lang="{lang}"><meta charset="utf-8"><title>RaceLens HK</title><style>{STYLE}</style><main><h1>RaceLens HK</h1><p>{esc(window)}</p><ul>{"".join(links)}</ul><small>{esc(end)}</small></main>',encoding='utf-8')
    (root/'manifest.json').write_text(json.dumps({'first_date':s['first_date'],'last_date':s['last_date'],'eligible_races':s['eligible_races'],'starter_rows':s['starter_rows'],'official_completeness':s.get('official_completeness'),'publication_status':s.get('publication_status'),'articles':report},ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>RaceLens HK</title><style>{STYLE}</style><main><h1>RaceLens HK</h1><p><a href="zh-Hant/index.html">中文版</a> · <a href="en/index.html">English</a></p></main>',encoding='utf-8')
    print(f'Generated {len(report)} local article packs: {root}',flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',nargs='?',type=Path,help='Existing analytics run containing summary, aggregates and bilingual PNGs');a=p.parse_args()
    if a.folder is None:
        root=Path(__file__).resolve().parent.parent/'outputs'/'patreon'/'analytics'
        candidates=[f for f in root.glob('*/analytics_summary.json') if json.loads(f.read_text(encoding='utf-8-sig')).get('chart_status')=='COMPLETE' and (f.parent/'zh-Hant').is_dir()]
        if not candidates:p.error('No completed bilingual analytics run found. Run analytics first or specify an existing folder.')
        a.folder=max(candidates,key=lambda f:f.parent.name).parent
    s=json.loads((a.folder/'analytics_summary.json').read_text(encoding='utf-8-sig'))
    stats=pd.read_csv(a.folder/'aggregate_statistics.csv'); spfile=a.folder/'market_surprise.csv';sp=pd.read_csv(spfile) if spfile.exists() and spfile.stat().st_size>10 else None
    make_posts(stats,a.folder,s,sp)
if __name__=='__main__':main()
