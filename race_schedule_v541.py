"""Official scheduled times, UTC storage; no guessed times."""
import re
from datetime import datetime, timezone, timedelta, date
from urllib.parse import urlencode
from sqlalchemy import text
HK=timezone(timedelta(hours=8))
DDL='''CREATE TABLE IF NOT EXISTS race_schedule (race_date DATE NOT NULL, course_raw VARCHAR(50) NOT NULL, race_no INT NOT NULL, scheduled_utc DATETIME NOT NULL, source_url VARCHAR(512) NOT NULL, recorded_at DATETIME(6) NOT NULL, PRIMARY KEY(race_date,course_raw,race_no)) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4'''
UPSERT='''INSERT INTO race_schedule (race_date,course_raw,race_no,scheduled_utc,source_url,recorded_at) VALUES (:race_date,:course_raw,:race_no,:scheduled_utc,:source_url,UTC_TIMESTAMP(6)) ON DUPLICATE KEY UPDATE source_url=IF(VALUES(scheduled_utc)<scheduled_utc,VALUES(source_url),source_url), scheduled_utc=LEAST(scheduled_utc,VALUES(scheduled_utc))'''

def official_url(day,course,race):
    return 'https://racing.hkjc.com/en-us/local/information/racecard?'+urlencode(dict(RaceNo=race,Racecourse=course,racedate=day.replace('-','/')))

def record(day,course,race,clock,url):
    return dict(race_date=date.fromisoformat(day),course_raw=course,race_no=int(race),scheduled_utc=datetime.fromisoformat(day+'T'+clock).replace(tzinfo=HK).astimezone(timezone.utc).replace(tzinfo=None),source_url=url)

def parse_card(body,day,course,race):
    # Require the requested race heading followed by its explicit meeting date, venue and time.
    venue={'HV':'Happy Valley','ST':'Sha Tin'}[course]
    d=date.fromisoformat(day)
    pattern=rf'(?im)^\s*Race\s+{int(race)}\s*[-–—][^\n]*\n\s*\w+,\s*{d.strftime("%B")}\s+0?{d.day},\s*{d.year},\s*{venue},\s*([01]\d|2[0-3]):([0-5]\d)\s*$'
    matches=re.findall(pattern,body)
    if len(set(matches))!=1: raise ValueError('No unique matching official race time')
    hour,minute=matches[0]
    return record(day,course,race,hour+':'+minute,official_url(day,course,race))

def capture(driver,day,course,race):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    driver.get(official_url(day,course,race))
    def extract(d):
        try: return parse_card(d.find_element(By.TAG_NAME,'body').text,day,course,race)
        except ValueError: return False
    return WebDriverWait(driver,12).until(extract)

def ensure_schedule(engine):
    with engine.begin() as c: c.execute(text(DDL))

def save_schedule(engine,rows):
    ensure_schedule(engine)
    if rows:
        with engine.begin() as c: c.execute(text(UPSERT),rows)

def seed_dec2(engine):
    # Verified individual HKJC cards; race 9 from the 26 Nov official announcement.
    day='2026-12-02'; times=['18:40','19:10','19:40','20:10','20:40','21:10','21:45','22:15','22:50']
    rows=[record(day,'HV',i,t,official_url(day,'HV',i) if i!=9 else 'https://www.hkjc.com/english/pressrelease/mcs01_showhtml.asp?SelType=NEWS&filename=20261126_151344_E_NEWS.htm') for i,t in enumerate(times,1)]
    save_schedule(engine,rows)
