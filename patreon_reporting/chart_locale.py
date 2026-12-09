"""Display-only Traditional Chinese localisation."""
import re
ZH = dict(line.split('|',1) for line in '''RaceLens HK / Racing Data Insights|RaceLens HK／賽馬數據透視
Descriptive intervals; market reference uses final odds.|描述性信賴區間；市場基準使用最終賠率。
Market rank by racecourse|各馬場熱門排名表現
Market rank|市場熱門排名
Draw and distance|檔位與途程
Draw and early position|檔位與早段走位
Early position and distance|早段走位與途程
Jockey outcomes|騎師入位表現
Previous finishing margin|上仗勝負距離
Days since previous recorded start|距離上次有紀錄出賽日數
Favourite outcomes by draw|大熱門與檔位
Carried weight / body weight|負磅佔馬匹體重比例
Observed top-three finishes and reference rates|實際入前三名率及比較基準
Observed / 95% CI|實際比率／95%信賴區間
Field-size reference|出賽馬數基準
Historical market reference|歷史市場基準
Top-three finishes (%)|入前三名率（%）
Descriptive intervals; market reference is retrospective. Official completeness unverified.|描述性信賴區間；市場基準使用最終賠率。尚未逐場核對官方賽果。
Does the draw matter?|檔位真的重要嗎？
Observed top-three rate by relative starting gate|按相對檔位劃分的實際入前三名率
Beyond the draw|檔位表現：超越市場預期？
Observed minus historical market reference · percentage points|實際入位率減歷史市場預期（百分點）
Draw × early position|檔位 × 早段走位
Observed top-three rate by draw and in-race position|按檔位及早段實際走位劃分的入前三名率
Does early position matter?|早段走位有多重要？
Top-three rate by observed early position · not a pre-race feature|按早段實際走位劃分的入前三名率（非賽前資料）
How the market performs|熱門馬的實際表現
Observed top-three rate by final win-odds rank|按最終獨贏賠率排名劃分的入前三名率
The weight question|負磅比例的影響？
Top-three rate by carried / body weight|按負磅佔馬匹體重比例劃分的入前三名率
Favourites and the draw|大熱門與檔位
Top-three rate among final-odds favourites|按最終獨贏賠率界定的大熱門入前三名率
Actual − expected (pp)|實際減預期（百分點）
Top-three rate (%)|入前三名率（%）
When favourites miss|大熱門有多常失位？
Outside the top three · final win-odds rank|未能入前三名比例（按最終獨贏賠率排名）
Beyond the last-start winner|上仗贏馬就一定較好？
Top-three finishes at the next recorded start|下一次有紀錄出賽的入前三名率
Time between starts|相隔多久再出賽？
Top-three rate by days since the previous recorded start|按距離上次有紀錄出賽日數劃分的入前三名率
of first favourites missed the top three|第一熱門未能入前三名
top-three rate after a narrow defeat|上仗窄負馬的入前三名率
top-three rate after a 15–28 day interval|相隔15–28日再出賽的入前三名率
Jockey market context|騎師市場表現指數
Actual / expected top-three count × 100 · alphabetical order|實際入位次數 ÷ 預期入位次數 × 100（按英文姓名排列）
Market surprise|市場爆冷指數
Average market-rank percentile of top-three finishers|入前三名馬匹的平均市場排名百分位
overall index / 100|整體指數／100
All races|整體賽事
TRACK / FORM|賽道／往績分析
MARKET WATCH|市場觀察
FORM INTELLIGENCE|往績研究
Front quarter|前置
Second quarter|中前置
Third quarter|中後置
Rear quarter|後置
Second favourite|第二熱門
Favourite|第一熱門
Ranks 3–4|第3–4熱門
Ranks 5–7|第5–7熱門
Ranks 8+|第8熱門或以下
Won last start|上仗勝出
Lost by ≤1 length|上仗負1馬位或以內
Lost by >1 length|上仗負超過1馬位
Happy Valley|跑馬地
Sha Tin|沙田
Inside|內檔
Middle|中檔
Outside|外檔
turf|草地
Turf|草地
all-weather|全天候跑道
AWT|全天候跑道
Whiskers: descriptive 95% race-bootstrap intervals.|誤差線：按賽事抽樣的95%描述性信賴區間。
 Diamond: historical market reference.| 菱形：歷史市場基準。
 n = starts; not predictions.| n = 出賽次數；並非預測。
n = starts; — = insufficient sample / unavailable. Descriptive rates, not predictions. See research charts for 95% intervals.|n = 出賽次數；— = 樣本不足或缺失。歷史比率並非預測；95%信賴區間見研究圖表。
* = conditional 95% interval excludes zero (unadjusted); not a causal effect. n = starts; — = insufficient sample / unavailable.|* = 條件式95%信賴區間不含零（未作多重比較校正），非因果效應。n = 出賽次數；— = 樣本不足或缺失。
100 = historical market reference. Conditional 95% intervals; not individual skill. Counts in brackets = starts.|100 = 歷史市場基準。條件式95%信賴區間；非個人能力指標。括號內為出賽次數。
Higher = less-fancied finishers. Each race weighted equally; descriptive 95% race-bootstrap intervals. Final odds only.|指數越高，入位馬越偏向冷門。每場權重相同；95%描述性信賴區間。使用最終賠率。
RESEARCH|研究版
INTERNAL DRAFT|內部草稿
DRAFT · QA PASSED|草稿／內部檢查通過
DRAFT · QA NOT CONFIRMED|草稿／內部檢查未確認
Source: HKJC-derived historical results (local database)|來源：本地資料庫（源自香港賽馬會歷史賽果）
Source: local historical race results|來源：本地歷史賽果'''.splitlines())

def zh_text(text):
    text=str(text).replace('\nquarter',' quarter').replace('\nfavourite',' favourite')
    if text in ZH:return ZH[text]
    for k in sorted(ZH,key=len,reverse=True):
        if k in text:text=text.replace(k,ZH[k])
    text=re.sub(r'(\d+(?:\.\d+)?)m\b',r'\1米',text)
    text=re.sub(r'(\d[\d,]*) races(?: in window)?',r'\1場賽事',text)
    text=re.sub(r'(\d[\d,]*) starts',r'\1次出賽',text)
    text=text.replace(' draw','').replace('· CI*','· *')
    text=re.sub(r'^(1-14|15-28|29-60|61-120|121\+)(?=$|\s+\()',lambda m:m.group(1).replace('-','–')+'日' if m.group(1)!='121+' else '121日以上',text)
    return text

def localise(fig,lang):
    if lang!='zh':return
    from matplotlib.text import Text
    for ax in fig.axes:
        # Fix categorical labels to prevent the locator replacing translated text on draw.
        for axis in (ax.xaxis,ax.yaxis):
            labels=axis.get_ticklabels(); old=[t.get_text() for t in labels]; new=[zh_text(t) for t in old]
            if old!=new:axis.set_ticks(axis.get_ticklocs(),labels=new)
    for t in fig.findobj(match=Text):
        old=t.get_text();new=zh_text(old)
        if old!=new:t.set_text(new)

def chinese_font():
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font
    for name in ['Microsoft JhengHei','Microsoft JhengHei UI','Noto Sans CJK HK','Noto Sans CJK TC','Noto Sans CJK JP','PingFang HK','PingFang TC','Arial Unicode MS']:
        try:
            face=FT2Font(font_manager.findfont(name,fallback_to_default=False))
            if all(face.get_char_index(ord(c)) for c in '香港賽馬數據繁體騎師檔位負磅'):return name
        except (ValueError,RuntimeError,OSError):pass
    raise RuntimeError('No Chinese font found. Install Microsoft JhengHei or Noto Sans CJK TC/HK, then restart Python.')

def source_label(s):return 'Source: HKJC-derived historical results (local database)' if s.get('source')=='MySQL read-only transaction' else 'Source: local historical race results'
