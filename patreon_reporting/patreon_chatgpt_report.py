"""Export a self-contained aggregate research briefing for manual upload to ChatGPT.
No network, API, database writes, raw starts, or prediction data.
"""
import argparse
import csv
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = ROOT / 'outputs' / 'patreon' / 'analytics'
CHARTS = {
    'reader_previous_margin.png': ['prior_margin'],
    'reader_draw_heatmap.png': ['draw_course_distance'],
    'reader_draw_market_delta.png': ['draw_course_distance'],
    'reader_jockey_index.png': ['jockey'],
    'reader_favourite_failure.png': ['market'],
    'reader_market_course.png': ['market_course'],
    'reader_market_surprise.png': ['surprise'],
    'reader_running_style.png': ['style_distance'],
    'reader_draw_style.png': ['draw_style'],
    'reader_weight_burden.png': ['burden_distance'],
    'reader_rest.png': ['rest'],
    'reader_favourite_draw.png': ['favourite_draw'],
}
NUM_INT = {'starts','races','distinct_horses','top3','valid','total','market_cell_starts','market_fallback_starts','market_unsupported_starts'}
SUMMARY_FIELDS = ('first_date','last_date','before','requested_races','observed_recent_races','eligible_races','starter_rows','top3_finishes','supported_groups','audit_version','analytics_version','structural_gate','official_completeness','publication_status','bootstrap_replicates','market_reference','race_level_bootstrap','source_limit','chart_status','visible_race_number_gaps','confirmed_cancelled_races')
METHOD = {
    'top3': 'Observed finish in positions 1–3, including dead heats. Starts are not unique horses; finish counts can exceed three per race.',
    'group_threshold': 'At least 60 starts and 20 distinct races for aggregate groups; surprise groups require at least 20 races. Missing groups are not zero.',
    'ci_low_pct / ci_high_pct': 'Descriptive 95% race-cluster bootstrap interval for the observed rate.',
    'random_baseline_pct / delta_pp': 'Average race-specific observed top-three count divided by field size; delta is observed rate minus that reference, in percentage points.',
    'market_expected_rate_pct / market_difference_pp': 'Historical expected rate based on final win-odds competition rank and field-size band over the prior 1095 days before the window. Fallback rank-only when detailed cell unsupported; each reference needs >=100 starts and >=30 races. Difference = observed minus expected in percentage points. Null means unavailable.',
    'market_index': '100 * observed top-three count / historical expected count. 100 is reference; not individual jockey skill, probability, or return on investment.',
    'market intervals': 'Conditional on fitted historical reference; not simultaneous intervals; repeated horses and meetings not fully accounted for. No pairwise or cross-window significance tests supplied.',
    'draw_group': 'Relative rank of starting gate among starters, split into thirds using (rank - 0.5) / field_size.',
    'style': 'Observed first recorded running position, split into quarters using (position - 1) / field_size. Retrospective, not known before the race.',
    'burden_band': 'Carried weight divided by recorded body weight, multiplied by 100; groups use right-closed boundaries.',
    'prior_margin_band': 'Previous recorded start: won, lost by <=1 length, lost by >1 length. Missing previous results excluded.',
    'rest_band': 'Days since previous recorded start, not necessarily actual rest or complete career history.',
    'surprise_index': 'Mean across races of average final-odds rank percentile among top-three finishers. 0–100, larger means less fancied finishers; not upset probability.',
    'course': 'HV = Happy Valley (跑馬地); ST = Sha Tin (沙田). TURF = grass; AWT = all-weather.',
    'units': 'rate_pct is a percent; pp is percentage points; n/starts is number of starts; races is distinct races. Jockey groups may overlap other analyses; never sum across families.'
}
PROMPT = ('請以本檔當期統計為唯一數字依據，為 RaceLens HK｜賽馬數據透視撰寫繁體中文 Patreon 研究文章。'
          '選擇最值得報道的1–3個數據發現，提供有吸引力但不誇張的標題、可直接貼上的正文、對應圖表檔名及 Tags；需要時另寫英文版。'
          '不要使用固定模板或假造數字、翻譯馬名/騎師名、賽果、因果或盈利結論。附樣本數、適用的不確定性和研究限制。'
          '圖表檔名只是索引，不代表已看過圖片；跨期比較只可描述差異，不可宣稱趨勢顯著。'
          '如有上期資料，優先找新的、有數據支持的研究角度；未提供發布紀錄時不要假定哪些主題已公開。'
          '保留原始核對及商業使用權狀態，不得宣稱已獲批准。')

def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def number(text, integer=False):
    if text is None or text.strip().lower() in ('','nan','none','null','na'):
        return None
    x=float(text)
    if not math.isfinite(x): return None
    if integer:
        if not x.is_integer(): raise ValueError(f'Non-integer count: {text}')
        return int(x)
    return x

def read_csv(path, text_cols, required, optional=False):
    if not path.is_file():
        if optional: return None
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8-sig', newline='') as f:
        rd=csv.DictReader(f)
        if not rd.fieldnames or not set(required).issubset(rd.fieldnames):
            if optional and path.stat().st_size <= 5: return []
            raise ValueError(f'Missing columns in {path.name}: {required}')
        return [{k: v if k in text_cols else number(v,k in NUM_INT) for k,v in row.items()} for row in rd]

def snapshot(folder):
    s=load_json(folder/'analytics_summary.json')
    if s.get('structural_gate') != 'PASS': raise ValueError(f'Structural gate not PASS: {folder.name}')
    if s.get('analytics_version') != '1.1': raise ValueError('Unsupported analytics version; check schema before export.')
    for k in ('first_date','last_date','eligible_races','starter_rows','supported_groups','top3_finishes'):
        if k not in s: raise ValueError(f'Missing summary field: {k}')
    stats=read_csv(folder/'aggregate_statistics.csv',{'analysis','group'},('analysis','group','starts','races','top3','rate_pct','ci_low_pct','ci_high_pct','market_expected_rate_pct','market_difference_pp'))
    if len(stats)!=s['supported_groups']: raise ValueError('Aggregate row count does not match summary.')
    keys=set()
    for r in stats:
        key=(r['analysis'],r['group'])
        if key in keys: raise ValueError(f'Duplicate aggregate group: {key}')
        keys.add(key)
        if not (60 <= r['starts'] <= s['starter_rows'] and 20 <= r['races'] <= s['eligible_races'] and 0 <= r['top3'] <= r['starts']): raise ValueError(f'Invalid group counts: {key}')
        if abs(r['rate_pct']-100*r['top3']/r['starts']) > .001: raise ValueError(f'Rate mismatch: {key}')
    sp=read_csv(folder/'market_surprise.csv',{'group'},('group','races','surprise_index','ci_low','ci_high'),optional=True)
    cov=read_csv(folder/'field_coverage.csv',{'field'},('field','valid','total','coverage_pct'),optional=True)
    if cov is not None and any(r['total'] != s['starter_rows'] for r in cov): raise ValueError('Field coverage total does not match summary.')
    return {k:s[k] for k in SUMMARY_FIELDS if k in s},stats,sp,cov

def previous_snapshot(folder,summary,stats):
    # Only strictly earlier end dates, same method version and structurally valid runs.
    choices=[]
    for f in folder.parent.glob('*/analytics_summary.json'):
        if f.parent.resolve()==folder.resolve(): continue
        try:
            s=load_json(f)
            if s.get('structural_gate')=='PASS' and s.get('analytics_version')==summary['analytics_version'] and s.get('audit_version')==summary.get('audit_version') and s.get('last_date','') and s['last_date']<summary['last_date']:
                choices.append((s['last_date'],f.parent.name,f.parent))
        except (OSError,ValueError,TypeError): continue
    for _,__,p in sorted(choices,reverse=True):
        try: old,rows,sp,cov=snapshot(p)
        except (OSError,ValueError,TypeError): continue
        return {'status':'available','summary':old,'aggregate_statistics':rows,'market_surprise':sp,'comparison_note':'Earlier window, same analytics/audit version; windows may overlap, composition and fitted market reference may change. No paired or trend significance test.'}
    return {'status':'no earlier compatible completed window found','comparison_note':'Do not invent previous-period changes.'}

def export_report(folder):
    folder=Path(folder).resolve()
    s,stats,sp,cov=snapshot(folder)
    families=Counter(r['analysis'] for r in stats)
    chart_index=[]
    for name,analyses in CHARTS.items():
        files={lang:rel for lang,rel in [('en',name),('zh-Hant','zh-Hant/'+name)] if (folder/rel).is_file()}
        if files:
            chart_index.append({'files':files,'analyses':analyses,'note':'File availability checked, not image contents.'})
    report={'report_format':'RaceLensHK_ChatGPT_Brief/1.0','generated_utc':datetime.now(timezone.utc).isoformat(),'purpose':'Private editorial research brief; not a publication or member CSV. No raw race rows, credentials or prediction diagnostics.',
            'suggested_editorial_request':PROMPT,'summary':s,'methodology':METHOD,'supported_groups_by_analysis':dict(families),'field_coverage':cov,'aggregate_statistics':stats,'market_surprise':sp,'available_reader_charts':chart_index,'previous_window':previous_snapshot(folder,s,stats),
            'editorial_notes':['Aggregate files must originate from the same run. Structural checks are not independent official verification.','Chart paths are relative to the analytics run folder. PNGs remain local unless separately uploaded.','No publication history is supplied. Tell ChatGPT which topics have already been published if needed.','Do not infer wagering profitability or causal relationships; no returns or odds payouts supplied.']}
    name=f"RaceLensHK_ChatGPT_Report_{s['last_date']}.json"
    path=folder/name;tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)
    print(f'ChatGPT research report: {path}',flush=True)
    return path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',nargs='?',type=Path);p.add_argument('--root',type=Path,default=DEFAULT_ROOT);a=p.parse_args()
    try:
        folder=a.folder
        if folder is None:
            candidates=sorted(a.root.glob('*/analytics_summary.json'),key=lambda f:f.parent.name)
            if not candidates: raise ValueError('No analytics run found. Run analytics first or specify a folder.')
            folder=candidates[-1].parent
        export_report(folder)
    except (OSError,ValueError,KeyError,TypeError) as e:
        p.exit(1,f'Report export failed: {e}\n')
if __name__=='__main__':main()
