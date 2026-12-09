"""Compose branded PNGs from deterministic charts and aggregate captions."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from chart_locale import chinese_font
from functools import lru_cache
PAPER='#f8f6f0'; INK='#142c3c'; TEAL='#087f78'; MUTED='#526674'; LINE='#dcded8'
LOGO=Path(__file__).with_name('racelens_emblem.png')
RESAMPLE=getattr(Image,'Resampling',Image)
@lru_cache(maxsize=64)
def font(size, zh=False, bold=False):
    family=chinese_font() if zh else 'DejaVu Sans'
    path=font_manager.findfont(font_manager.FontProperties(family=family,weight='bold' if bold else 'normal'),fallback_to_default=False)
    for i in range(16):
        try: f=ImageFont.truetype(path,size,index=i)
        except OSError: break
        if f.getname()[0].casefold()==family.casefold(): return f
    return ImageFont.truetype(path,size)
def wrap(draw,text,f,maxwidth,zh):
    words=list(text) if zh else text.split(' ')
    sep='' if zh else ' '; lines=[]; cur=''
    for word in words:
        cand=cur+sep+word if cur else word
        if cur and draw.textlength(cand,font=f)>maxwidth:
            lines.append(cur);cur=word
        else:cur=cand
        while draw.textlength(cur,font=f)>maxwidth:
            k=1
            while k<len(cur) and draw.textlength(cur[:k+1],font=f)<=maxwidth:k+=1
            lines.append(cur[:k]);cur=cur[k:]
    if cur:lines.append(cur)
    return lines
def compose(path,caption,zh=False):
    path=Path(path)
    with Image.open(path) as im: base=im.convert('RGBA'); dpi=im.info.get('dpi',(180,180))
    w,h=base.size; scale=w/1440; margin=round(w*.055)
    with Image.open(LOGO) as im: emblem=im.convert('RGBA')
    size=round(w*.065); emblem.thumbnail((size,size),RESAMPLE.LANCZOS)
    base.alpha_composite(emblem,(w-margin-emblem.width,round(w*.012)))
    wf=font(round(w*.068),False,True); t='RaceLens HK'
    dummy=ImageDraw.Draw(Image.new('RGBA',(1,1))); b=dummy.textbbox((0,0),t,font=wf)
    mark=Image.new('RGBA',(b[2]-b[0]+16,b[3]-b[1]+16)); md=ImageDraw.Draw(mark)
    md.text((8-b[0],8-b[1]),t,font=wf,fill=(20,44,60,25))
    mark=mark.rotate(25,RESAMPLE.BICUBIC,expand=True)
    if path.stem.startswith('research_'):
        # Research panels have compact plot areas: keep watermark clear of the legend.
        top=round(w*.155); bottom=h-round(w*.165)
        mark.thumbnail((round(w*.50),max(36,bottom-top)),RESAMPLE.LANCZOS)
        base.alpha_composite(mark,(int(w*.625-mark.width/2),int((top+bottom-mark.height)/2)))
    else:
        base.alpha_composite(mark,((w-mark.width)//2,max(round(w*.19),int(h*.53-mark.height/2))))
    body=font(round(36*scale),zh); head=font(round(37*scale),zh,True); foot=font(round(27*scale),zh)
    labels=('讀圖指南','數據重點','如何理解') if zh else ('How to read','Key finding','Interpretation')
    blocks=[]; line_height=round(52*scale); head_height=round(56*scale); gap=round(23*scale)
    for label,key in zip(labels,('how_to_read','key_finding','interpretation')):
        lines=wrap(dummy,caption[key],body,w-2*margin-round(25*scale),zh)
        blocks.append((label,lines))
    pad=round(32*scale); footer_h=round(164*scale)
    extra=pad*2+sum(head_height+line_height*len(lines)+gap for _,lines in blocks)+footer_h
    out=Image.new('RGBA',(w,h+extra),PAPER);out.alpha_composite(base,(0,0));d=ImageDraw.Draw(out)
    d.line((margin,h+pad//2,w-margin,h+pad//2),fill=LINE,width=max(1,round(2*scale)))
    y=h+pad
    for label,lines in blocks:
        d.rounded_rectangle((margin,y+round(6*scale),margin+round(7*scale),y+round(42*scale)),radius=round(3*scale),fill=TEAL)
        d.text((margin+round(24*scale),y),label,font=head,fill=TEAL)
        y+=head_height
        for text in lines:
            d.text((margin+round(24*scale),y),text,font=body,fill=INK);y+=line_height
        y+=gap
    d.line((margin,y,w-margin,y),fill=LINE,width=max(1,round(2*scale)));y+=round(20*scale)
    disclaim='歷史統計僅供研究及參考，不代表未來賽果。' if zh else 'Historical statistics for research; not a guarantee of future results.'
    copyright='© RaceLens HK · 原創分析及圖表設計' if zh else '© RaceLens HK · Original analysis and visualisation'
    for text,c in [(disclaim,MUTED),(copyright,MUTED),('patreon.com/RaceLensHK',TEAL)]:
        d.text((margin,y),text,font=foot,fill=c);y+=round(40*scale)
    tmp=path.with_suffix('.tmp.png');out.convert('RGB').save(tmp,dpi=dpi);tmp.replace(path)
