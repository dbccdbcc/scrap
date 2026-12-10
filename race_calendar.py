"""Independent official Raceform PDF assistant; no scraper or model imports."""
import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen

HK = timezone(timedelta(hours=8))
ROOT = 'https://racing.hkjc.com/racing/content/PDF/RaceCard/'
BASE = Path(__file__).resolve().parent / 'outputs' / 'race_calendar'
LIMIT = 30 * 1024 * 1024
DDL = '''CREATE TABLE IF NOT EXISTS race_meetings (
 race_date DATE NOT NULL, course CHAR(2) NOT NULL, season VARCHAR(9) NOT NULL,
 status VARCHAR(24) NOT NULL, race_count INT NULL, source_url VARCHAR(512) NOT NULL,
 count_source_url VARCHAR(512) NULL, last_updated DATETIME(6) NOT NULL,
 count_checked_at DATETIME(6) NULL, PRIMARY KEY(race_date,course)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4'''
LOG_DDL = '''CREATE TABLE IF NOT EXISTS race_calendar_pdf_imports (
 season VARCHAR(9) NOT NULL, pdf_hash CHAR(64) NOT NULL, meeting_date DATE NOT NULL,
 version_at DATETIME NOT NULL, changes_json LONGTEXT NOT NULL,
 imported_at DATETIME(6) NOT NULL, PRIMARY KEY(season,pdf_hash)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4'''

def hk_today():
    return datetime.now(HK).date()

def pdf_url(day):
    return ROOT + date.fromisoformat(str(day)).strftime('%Y%m%d') + '_starter_all.pdf'

def download(day):
    url = pdf_url(day)
    with urlopen(Request(url, headers={'User-Agent':'Mozilla/5.0'}), timeout=30) as response:
        if response.geturl() != url: raise ValueError('Unexpected PDF redirect')
        data = response.read(LIMIT+1)
    return data

def parse_pdf(data, expected_day=None, expected_course=None):
    if not data.startswith(b'%PDF-') or len(data)>LIMIT: raise ValueError('Invalid PDF or size limit exceeded')
    try: import fitz
    except ImportError as exc: raise RuntimeError('Install requirements_calendar.txt using GUI Python first') from exc
    with fitz.open(stream=data, filetype='pdf') as doc:
        if not 3 <= len(doc) <= 150: raise ValueError('Unexpected Raceform page count')
        cover=doc[0].get_text()
        m=re.search(r'\b(\d{2})\s*\|\s*(\d{2})\s*\|\s*(\d{4})\b',cover)
        v=re.search(r'Data as at:\s*(\d{1,2}:\d{2})\s+on\s+(\d{1,2} [A-Za-z]{3} \d{4})',cover)
        if not m or not v or 'Final Version' not in cover: raise ValueError('Final Raceform cover/version not recognized')
        day=date(int(m[3]),int(m[2]),int(m[1]))
        version=datetime.strptime(v[2]+' '+v[1],'%d %b %Y %H:%M')
        if version.date()>day or (day-version.date()).days>7: raise ValueError('Unexpected publication date')
        if expected_day is not None and str(day)!=str(expected_day): raise ValueError('PDF date mismatch')
        pages=[p.get_text(sort=True) for p in doc]
        quick=[t for t in pages if re.search(r'Quick Reference\s*[-–—]\s*\d',t[:220])]
        numbers=[]
        for t in quick:
            numbers.extend(int(n) for n in re.findall(r'\bRace\s+(\d+)\s+[A-Z]',t))
        if not numbers or sorted(numbers)!=list(range(1,len(numbers)+1)) or len(numbers)>20:
            raise ValueError('Quick Reference race numbers missing, duplicated or non-contiguous')
        # Cover venue is graphical in supplied PDF; corroborate with current-date runner rows.
        ds=rf'0?{day.day}/0?{day.month}/{day.year%100:02d}'
        matches=[(int(n),c) for t in pages for n,c in re.findall(rf'^\s*(\d+)\s+{ds}\s+\S+\s+\S+\s+(HV|ST|AWT)\b',t,re.M)]
        venues={'ST' if c=='AWT' else c for _,c in matches}
        if len(venues)!=1 or len({n for n,_ in matches})!=len(numbers): raise ValueError('Current-date runner venue/race count not corroborated')
        course=venues.pop()
        if expected_course and course!=expected_course: raise ValueError('PDF course mismatch; check official fixture changes')
        fixtures=[]; season=None; fixture_pages=0
        for i,p in enumerate(doc):
            t=p.get_text()
            header=re.match(r'\s*Racing Fixtures\s*[—–-]\s*(\d{4})\s*/\s*(\d{4})\s+Season',t)
            if not header: continue
            fixture_pages+=1
            s=int(header[1]); e=int(header[2])
            if e!=s+1 or not date(s,8,1)<=day<=date(e,7,31): raise ValueError('Season mismatch')
            if season is not None and season!=f'{s}/{e}': raise ValueError('Mixed seasons')
            season=f'{s}/{e}'
            records=re.split(r'(?m)^\s*(\d{1,2}\.\d{1,2}\.\d{4})\s+(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b',t[header.end():])
            for j in range(1,len(records),3):
                d=datetime.strptime(records[j],'%d.%m.%Y').date(); weekday=records[j+1]; rest=records[j+2].strip()
                venue=re.search(r'\.{3,}\s*(Sha Tin|Happy Valley)\s*$',rest)
                if not venue: raise ValueError(f'Unrecognized/non-local fixture row {d}; no import')
                if d.strftime('%a')!=weekday or not day<d<=date(e,7,31): raise ValueError(f'Invalid future fixture {d}')
                fixtures.append((d.isoformat(),{'Sha Tin':'ST','Happy Valley':'HV'}[venue[1]]))
        if not fixture_pages or not fixtures or fixtures!=sorted(set(fixtures)) or len({d for d,c in fixtures})!=len(fixtures):
            raise ValueError('Fixture section empty, duplicated or out of order; manual review required')
        return dict(day=str(day),course=course,count=len(numbers),season=season,version=version.isoformat(' '),fixtures=fixtures,sha256=hashlib.sha256(data).hexdigest(),url=pdf_url(day))

def changes(existing, report):
    incoming=set(report['fixtures']); incoming.add((report['day'],report['course']))
    old={(str(d)[:10],c):s for d,c,s in existing}
    return {'added':sorted(incoming-set(old)), 'review':sorted(k for k,s in old.items() if k[0]>=report['day'] and k not in incoming and s!='review'), 'restored':sorted(k for k in incoming if old.get(k)=='review')}

def archive(data,report):
    BASE.mkdir(parents=True,exist_ok=True)
    path=BASE/(report['day'].replace('-','')+'_'+report['sha256'][:16]+'.pdf')
    path.write_bytes(data)
    return path

def save_pdf(connect, report):
    conn=connect()
    try:
        with conn.cursor() as cur:
            cur.execute(DDL); cur.execute(LOG_DDL)
            cur.execute('SELECT meeting_date,version_at,pdf_hash FROM race_calendar_pdf_imports WHERE season=%s ORDER BY meeting_date DESC,version_at DESC LIMIT 1 FOR UPDATE',(report['season'],))
            last=cur.fetchone()
            if last:
                key=(str(last[0])[:10],str(last[1])[:19]); new=(report['day'],report['version'])
                if new<key or (new==key and last[2]!=report['sha256']): raise ValueError('Older or conflicting PDF version; no calendar updates')
                if new==key: return {'added':[],'review':[],'restored':[],'unchanged':True}
            cur.execute('SELECT race_date,course,status FROM race_meetings WHERE season=%s FOR UPDATE',(report['season'],))
            diff=changes(cur.fetchall(),report)
            for d,c in diff['review']:
                cur.execute("UPDATE race_meetings SET status='review',last_updated=UTC_TIMESTAMP(6) WHERE race_date=%s AND course=%s",(d,c))
            for d,c in report['fixtures']+[(report['day'],report['course'])]:
                cur.execute('''INSERT INTO race_meetings (race_date,course,season,status,source_url,last_updated) VALUES (%s,%s,%s,'scheduled',%s,UTC_TIMESTAMP(6)) ON DUPLICATE KEY UPDATE status='scheduled',source_url=VALUES(source_url),last_updated=UTC_TIMESTAMP(6)''',(d,c,report['season'],report['url']))
            cur.execute('UPDATE race_meetings SET race_count=%s,count_source_url=%s,count_checked_at=UTC_TIMESTAMP(6) WHERE race_date=%s AND course=%s',(report['count'],report['url'],report['day'],report['course']))
            cur.execute('INSERT INTO race_calendar_pdf_imports (season,pdf_hash,meeting_date,version_at,changes_json,imported_at) VALUES (%s,%s,%s,%s,%s,UTC_TIMESTAMP(6))',(report['season'],report['sha256'],report['day'],report['version'],json.dumps(diff)))
        conn.commit(); return diff
    except Exception:
        conn.rollback(); raise
    finally: conn.close()

def next_meeting(connect):
    conn=connect()
    try:
        with conn.cursor() as cur:
            cur.execute('SELECT race_date,course,status FROM race_meetings WHERE race_date >= %s ORDER BY race_date,course LIMIT 2',(hk_today(),))
            rows=cur.fetchall()
        if not rows: raise ValueError('No upcoming saved meeting; import a recent official PDF first')
        if rows[0][2]!='scheduled' or (len(rows)>1 and rows[0][0]==rows[1][0]): raise ValueError('Next meeting requires review; check official announcement/import latest PDF')
        return str(rows[0][0])[:10],rows[0][1]
    finally: conn.close()
