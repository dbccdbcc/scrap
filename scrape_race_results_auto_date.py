"""
@author: Daniel
"""
import gc
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException, WebDriverException
import os
from dotenv import load_dotenv
import pymysql
from bs4 import BeautifulSoup
import re
import argparse
from datetime import date

# -- Environment and DB Setup --
# Usage: python scrape_race_results_auto_date.py --date 2026-11-29
parser = argparse.ArgumentParser(
    description="Insert/find a date in racedates and scrape HKJC results for that date"
)
parser.add_argument("--date", required=True, help="Race date in YYYY-MM-DD format")
args = parser.parse_args()
try:
    requested_date = date.fromisoformat(args.date)
except ValueError:
    parser.error("--date must be a real date in YYYY-MM-DD format")

load_dotenv()
db_config = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
    "charset": "utf8mb4"
}
conn = pymysql.connect(**db_config)
cursor = conn.cursor()

# Use the selected date's actual racedates.id; do NOT assume MAX(raceDateId)+1.
cursor.execute(
    "SELECT id, RaceDate FROM racedates WHERE DATE(RaceDate) = %s ORDER BY id LIMIT 1",
    (requested_date,)
)
existing_date = cursor.fetchone()
if existing_date is None:
    # Assumes racedates.id is AUTO_INCREMENT (as in the current workflow).
    cursor.execute("INSERT INTO racedates (RaceDate) VALUES (%s)", (requested_date,))
    date_id = cursor.lastrowid
    conn.commit()
    print(f"✅ Inserted {requested_date.isoformat()} into racedates with id={date_id}")
else:
    date_id = existing_date[0]
    print(f"ℹ️ {requested_date.isoformat()} already exists in racedates (id={date_id})")

race_dates = [{"id": date_id, "RaceDate": requested_date.strftime("%Y/%m/%d")}]
dayRemaining = len(race_dates)

# ---- Driver starter function
def start_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    try:
        return webdriver.Chrome(options=options)
    except WebDriverException as e:
        detail = (e.msg or "").strip().splitlines()
        print(f"❌ ChromeDriver startup failed: {type(e).__name__}: {detail[0] if detail else 'No additional details'}")
        raise SystemExit(1)

N_RESTART = 10  # Restart ChromeDriver every 10 dates

driver = start_driver()
wait = WebDriverWait(driver, 15)

# --- Function for parsing surface/track/going from HTML ---
def parse_race_conditions(soup):
    text = soup.get_text(separator="\n", strip=True)
    going = None
    surface = None
    track = None

    # Extract Going
    going_match = re.search(r"Going\s*:\s*([^\n]+)", text, re.IGNORECASE)
    if going_match:
        going = going_match.group(1).strip().upper()

    # Extract Surface and Track from 'Course : ...'
    course_match = re.search(r"Course\s*:\s*([^\n]+)", text, re.IGNORECASE)
    if course_match:
        course_field = course_match.group(1).strip().upper()
        # Surface
        if "ALL WEATHER" in course_field:
            surface = "ALL WEATHER TRACK"
            track = "ALL WEATHER TRACK"
        elif "TURF" in course_field:
            surface = "TURF"
            m = re.search(r'"([A-E](?:\+\d)?)"\s*COURSE', course_field)
            if m:
                track = m.group(1)
        else:
            surface = course_field

    if surface == "TURF" and track is None:
        m2 = re.search(r'"([A-E](?:\+\d)?)"\s*COURSE', text)
        if m2:
            track = m2.group(1)

    return surface, track, going

def parse_race_info(race_info):
    race_class = None
    distance = None

    if '-' in race_info:
        race_class = race_info.split('-')[0].strip()
    else:
        race_class = race_info.strip()

    dist_match = re.search(r'(\d{3,4})\s*M', race_info)
    if dist_match:
        distance = int(dist_match.group(1))
    return race_class, distance

for i, entry in enumerate(race_dates):
    # === Driver restart logic ===
    if i > 0 and i % N_RESTART == 0:
        try:
            driver.quit()
        except Exception:
            pass
        gc.collect()
        print(f"♻️ Restarting ChromeDriver after {N_RESTART} dates")
        driver = start_driver()
        wait = WebDriverWait(driver, 15)

    date_id = entry["id"]
    date_str = entry["RaceDate"]
    for course in ["ST", "HV"]:
        race_exists = False
        race_no = 1
        url = f"https://racing.hkjc.com/racing/information/English/Racing/LocalResults.aspx?RaceDate={date_str}&Racecourse={course}&RaceNo={race_no}"

        try:
            driver.get(url)
            wait.until(EC.presence_of_element_located((By.XPATH, "//table[.//td[contains(text(),'Pla.')]]")))
            race_exists = True
        except (TimeoutException, NoSuchElementException):
            print(f"ℹ️ {date_str} {course} R1: results not found or page timed out; skipping course")
            continue
        except WebDriverException as e:
            detail = (e.msg or "No additional details").splitlines()[0] if (e.msg or "").strip() else "No additional details"
            print(f"❌ {date_str} {course} R1: {type(e).__name__}: {detail}")
            raise SystemExit(1)

        if race_exists:
            print(f"🔁 {date_str} {course} R1 exists, checking races 1–11")
            race_range = range(1, 12) if course == "ST" else range(1, 12)
            print(f"{dayRemaining} day(s) left")
            dayRemaining = dayRemaining - 1
            for race_no in race_range:
                url = f"https://racing.hkjc.com/racing/information/English/Racing/LocalResults.aspx?RaceDate={date_str}&Racecourse={course}&RaceNo={race_no}"
                try:
                    driver.get(url)
                    wait.until(EC.presence_of_element_located((By.XPATH, "//table[.//td[contains(text(),'Pla.')]]")))

                    html = driver.page_source
                    soup = BeautifulSoup(html, "html.parser")
                    surface, track, going = parse_race_conditions(soup)
                    
                    race_info = "N/A"
                    try:
                        td_elements = driver.find_elements(By.XPATH, "//td")
                        for td in td_elements:
                            lines = td.text.strip().splitlines()
                            for line in lines:
                                if "M" in line and any(word in line for word in ("Class", "Group", "Restricted", "Griffin", "Hong", "4 Year Olds")):
                                    race_info = line.strip()
                                    raise StopIteration
                    except StopIteration:
                        pass
                    except NoSuchElementException:
                        pass

                    race_class, distance = parse_race_info(race_info)
                    table = driver.find_element(By.XPATH, "//table[.//td[contains(text(),'Pla.')]]")
                    rows = table.find_elements(By.TAG_NAME, "tr")[1:]

                    for row in rows:
                        cells = row.find_elements(By.TAG_NAME, "td")
                        min_expected_cols = 12
                        cell_texts = [cell.text.strip() for cell in cells]
                        if len(cell_texts) < min_expected_cols:
                            print(f"⚠️ Row has {len(cells)} cells. Padding with N/A: {cell_texts}")
                        while len(cell_texts) < min_expected_cols:
                            cell_texts.append("N/A")
                    
                        data = {
                            "Date": date_str,
                            "Course": course,
                            "RaceNo": race_no,
                            "RaceInfo": race_info,
                            "Pla": cell_texts[0],
                            "HorseNo": cell_texts[1],
                            "Horse": cell_texts[2],
                            "Jockey": cell_texts[3],
                            "Trainer": cell_texts[4],
                            "ActWt": cell_texts[5],
                            "DeclaredWt": cell_texts[6],
                            "Draw": cell_texts[7],
                            "LBW": cell_texts[8],
                            "RunningPosition": cell_texts[9],
                            "FinishTime": cell_texts[10],
                            "WinOdds": cell_texts[11],
                            "URL": url,
                            "RaceDateId": date_id,
                            "Race_class": race_class,
                            "Distance": distance,
                            "Surface": surface,
                            "Track": track,
                            "Going": going
                        }

                        sql = """
                            INSERT INTO race_results (
                                race_date, course, race_no, race_info,
                                pla, horse_no, horse, jockey, trainer,
                                act_wt, declared_wt, draw_no, lbw,
                                running_position, finish_time, win_odds, url, raceDateId,
                                race_class, distance, surface, track, going
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """
                        values = (
                            data["Date"], data["Course"], data["RaceNo"], data["RaceInfo"],
                            data["Pla"], data["HorseNo"], data["Horse"], data["Jockey"], data["Trainer"],
                            data["ActWt"], data["DeclaredWt"], data["Draw"], data["LBW"],
                            data["RunningPosition"], data["FinishTime"], data["WinOdds"], data["URL"], data["RaceDateId"],
                            data["Race_class"],data["Distance"],data["Surface"], data["Track"], data["Going"]
                        )
                        try:
                            # Avoid duplicate horse results when rerunning the same date.
                            cursor.execute(
                                """SELECT 1 FROM race_results
                                   WHERE raceDateId = %s AND course = %s
                                     AND race_no = %s AND horse_no = %s
                                   LIMIT 1""",
                                (date_id, course, race_no, data["HorseNo"])
                            )
                            if cursor.fetchone():
                                print(f"↪️ Already scraped: {date_str} {course} R{race_no} horse {data['HorseNo']}")
                                continue
                            cursor.execute(sql, values)
                        except Exception as e:
                            print(f"❌ DB Insert error on {date_str} {course} R{race_no} row: {cell_texts}")
                            print(f"    SQL values: {values}")
                            print(f"    Exception: {e}")
                            continue
                        
                    conn.commit()  # Preserve completed races if a later race fails.
                    print(f"✅ {date_str} {course} R{race_no} processed; changes committed")
                    try:
                        del rows
                    except: pass
                    try:
                        del table
                    except: pass
                    try:
                        del td_elements
                    except: pass
                    gc.collect()
                except (TimeoutException, NoSuchElementException):
                    conn.rollback()
                    print(f"ℹ️ {date_str} {course} R{race_no}: results not found or page timed out; skipped")
                except WebDriverException as e:
                    conn.rollback()
                    detail = (e.msg or "No additional details").splitlines()[0] if (e.msg or "").strip() else "No additional details"
                    print(f"❌ {date_str} {course} R{race_no}: {type(e).__name__}: {detail}")
                    raise SystemExit(1)
                except Exception as e:
                    conn.rollback()
                    print(f"⚠️ Skipped: {date_str} {course} R{race_no}: {type(e).__name__}: {e}")

# Finalize
conn.commit()
cursor.close()
conn.close()
try:
    driver.quit()
except WebDriverException as e:
    print(f"⚠️ ChromeDriver shutdown: {type(e).__name__}")
print("✅ Race-date scrape finished. Check skipped races above (if any).")
