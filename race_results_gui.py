import os
import json
import time
import sys
import queue
import threading
import subprocess
from pathlib import Path
from datetime import date, datetime, timezone, timedelta
import tkinter as tk
from tkinter import ttk, messagebox

BASE = Path(__file__).resolve().parent
SCRAPER = BASE / 'scrape_race_results_auto_date.py'


def connect():
    from dotenv import load_dotenv
    import pymysql
    load_dotenv(BASE / '.env')
    return pymysql.connect(host=os.getenv('DB_HOST'), user=os.getenv('DB_USER'),
                           password=os.getenv('DB_PASSWORD'), database=os.getenv('DB_NAME'),
                           charset='utf8mb4', connect_timeout=10)


def read_dates():
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute('''SELECT d.id, d.RaceDate, COUNT(r.raceDateId),
                COUNT(DISTINCT r.course, r.race_no)
                FROM racedates d LEFT JOIN race_results r ON r.raceDateId=d.id
                GROUP BY d.id, d.RaceDate ORDER BY d.RaceDate DESC''')
            return cur.fetchall()
    finally:
        conn.close()


def diagnostic_summary(snapshot):
    """One row per race, based on the original first-ranked horse."""
    import pandas as pd
    key = ['race_date', 'course_raw', 'race_no']
    first = snapshot.loc[snapshot['rank_in_race'].eq(1)].copy()
    if first.empty or first.duplicated(key).any() or len(first) != len(snapshot[key].drop_duplicates()):
        raise ValueError('Snapshot must contain exactly one first-ranked horse per race.')
    first = first.sort_values(key)
    out = first[key + ['horse_no', 'horse', 'jockey']].copy()
    for source, target in [('proba_top3', 'probability_pct'),
                           ('race_adjusted_probability', 'adjusted_probability_pct'),
                           ('first_second_gap', 'gap_pp')]:
        out[target] = pd.to_numeric(first[source], errors='raise') * 100
    out['agreement'] = first['agreement']
    out['historical_n'] = pd.to_numeric(first['historical_n'], errors='raise').astype('Int64')
    out['historical_hit_rate_pct'] = pd.to_numeric(first['historical_hit_rate'], errors='raise') * 100
    for col in ['prediction_run_id', 'predicted_at_utc', 'model_id', 'ranker_id', 'db_archived']:
        if col in first:
            out[col] = first[col]
    return out.reset_index(drop=True)


def write_diagnostic_summary(summary, path):
    """Write an Excel-compatible CSV, without leaving a partial file on failure."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.diagnostic_', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        summary.to_csv(temp, index=False, encoding='utf-8-sig', float_format='%.8f')
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)
    return path


# Strict allowlist: never export internal identifiers, experimental probabilities,
# historical calibration bands, local paths or database status to members.
CLEAN_DIAGNOSTIC_COLUMNS = [
    'race_date', 'course_raw', 'race_no', 'horse_no', 'horse', 'jockey',
    'probability_pct', 'gap_pp', 'agreement',
]


def clean_diagnostic_summary(summary):
    import pandas as pd
    import math
    out = summary.loc[:, CLEAN_DIAGNOSTIC_COLUMNS].copy()
    key = ['race_date', 'course_raw', 'race_no']
    if out.empty or out[key].isna().any().any() or out.duplicated(key).any():
        raise ValueError('Clean export requires one first-ranked horse per race.')
    for col in ('race_no', 'horse_no'):
        v = pd.to_numeric(out[col], errors='raise')
        if not v.map(lambda x: math.isfinite(x) and x > 0 and x == int(x)).all():
            raise ValueError('Invalid '+col)
        out[col] = v.astype(int)
    for col in ('probability_pct', 'gap_pp'):
        v = pd.to_numeric(out[col], errors='raise')
        if not v.between(0, 100).all():
            raise ValueError('Invalid '+col)
        out[col] = v
    # Preserve missing/unknown agreement instead of converting it into disagreement.
    out['agreement'] = out['agreement'].fillna('unknown').astype(str).str.strip().str.lower()
    if not out['agreement'].isin(['agree', 'disagree', 'unknown']).all():
        raise ValueError('Unexpected agreement label; review internal diagnostic CSV.')
    # Protect Excel from formula-like text fields without changing ordinary names.
    for col in ('horse', 'jockey'):
        out[col] = out[col].fillna('').astype(str).map(
            lambda s: "'"+s if s.lstrip().startswith(('=', '+', '-', '@')) or s.startswith(('\t','\r','\n')) else s)
    return out.sort_values(key).reset_index(drop=True)


def clean_diagnostic_target(summary, folder):
    import pandas as pd
    days = summary['race_date'].astype(str).str[:10].unique()
    courses = summary['course_raw'].astype(str).unique()
    if len(days) != 1 or date.fromisoformat(days[0]).isoformat() != days[0]:
        raise ValueError('Expected one valid meeting date.')
    if not set(courses).issubset({'HV','ST'}):
        raise ValueError('Unexpected course code.')
    course = courses[0] if len(courses) == 1 else 'ALL'
    stamps = pd.to_datetime(summary['predicted_at_utc'], utc=True, errors='raise')
    if stamps.isna().any() or stamps.nunique() != 1:
        raise ValueError('Expected one valid prediction timestamp.')
    stamp = stamps.iloc[0].strftime('%Y%m%dT%H%M%S%fZ')
    return Path(folder) / f'RaceLensHK_Diagnostics_{days[0]}_{course}_{stamp}.csv'


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.busy = False
        self.rows = []
        root.title('HKJC | Horse Racing Manager V6 — GUI fix 2 (V5.5.1 production)')
        width = min(1100, max(760, root.winfo_screenwidth()-40))
        height = min(820, max(600, root.winfo_screenheight()-100))
        root.geometry(f'{width}x{height}')
        root.minsize(760, 600)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TButton', padding=7)
        style.configure('Treeview', rowheight=25)
        frame = ttk.Frame(root, padding=10)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='Horse Racing Manager V6 — GUI fix 2', font=('Segoe UI', 22, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='Historical results • Race cards • Model training • Predictions').pack(anchor='w', pady=(2,8))
        self.status = tk.StringVar(value='Ready')
        self.elapsed = tk.StringVar(value='Elapsed: 00:00:00')
        self.started_at = None
        self.job_label = ''
        status_frame = ttk.Frame(frame)
        status_frame.pack(fill='x', pady=(0,3))
        ttk.Label(status_frame,textvariable=self.status).pack(side='left')
        ttk.Label(status_frame,textvariable=self.elapsed).pack(side='right')
        self.progress = ttk.Progressbar(frame, mode='indeterminate', maximum=100)
        self.progress.pack(fill='x', pady=(0,6))
        # The bottom panel has its own fixed pixel allocation. Notebook requested
        # heights cannot push it out of the window (including Windows DPI scaling).
        self.split = ttk.Frame(frame)
        self.split.pack(fill='both', expand=True)
        self.split.columnconfigure(0, weight=1)
        self.split.rowconfigure(0, weight=1, minsize=0)
        self.split.rowconfigure(1, weight=0)
        self.split.rowconfigure(2, weight=0)
        tabs = ttk.Notebook(self.split, height=1)
        self.tabs = tabs
        tabs.grid(row=0, column=0, sticky='nsew')
        self.divider = tk.Frame(self.split, height=9, cursor='sb_v_double_arrow', bg='#a8a8a8')
        self.divider.grid(row=1, column=0, sticky='ew')
        self.divider.bind('<ButtonPress-1>', self.start_log_drag)
        self.divider.bind('<B1-Motion>', self.drag_log)
        history = ttk.Frame(tabs, padding=8)
        card = ttk.Frame(tabs, padding=12)
        tabs.add(history, text='Historical Results')
        tabs.add(card, text='Race Card')
        bar = ttk.LabelFrame(history, text='Add or scrape a race date', padding=10)
        bar.pack(fill='x')
        self.date = tk.StringVar(value='')
        ttk.Label(bar, text='Race date (YYYY-MM-DD)').pack(side='left', padx=(0,8))
        ttk.Entry(bar, textvariable=self.date, width=15).pack(side='left', padx=(0,8))
        self.buttons = []
        self.button(bar, 'Add date only', lambda: self.date_action(False))
        self.button(bar, 'Add & scrape', lambda: self.date_action(True))
        actions = ttk.Frame(history)
        actions.pack(fill='x', pady=12)
        self.button(actions, 'Refresh dates', self.refresh)
        self.button(actions, 'Scrape selected', self.selected)
        self.button(actions, 'Recover missing', lambda: self.recover(False))
        self.button(actions, 'Rebuild all', lambda: self.recover(True))
        self.summary = tk.StringVar(value='Connect to MySQL to load dates.')
        ttk.Label(history, textvariable=self.summary).pack(anchor='w', pady=(0,5))
        table_frame = ttk.Frame(history)
        table_frame.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(table_frame, columns=('id','date','races','rows','status'), show='headings', height=9, selectmode='extended')
        for key, title, width in [('id','ID',65),('date','Race date',140),('races','Races stored',100),('rows','Horse rows',100),('status','Data status',170)]:
            self.tree.heading(key,text=title)
            self.tree.column(key,width=width,anchor='center')
        sb = ttk.Scrollbar(table_frame,orient='vertical',command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side='left',fill='both',expand=True)
        sb.pack(side='right',fill='y')
        self.tree.bind('<<TreeviewSelect>>', self.pick)
        ttk.Label(card, text='Scrape upcoming race card', font=('Segoe UI', 16, 'bold')).pack(anchor='w', pady=(0,12))
        form = ttk.Frame(card)
        form.pack(anchor='w', fill='x')
        self.card_date = tk.StringVar()
        self.card_course = tk.StringVar(value='ST')
        self.card_races = tk.StringVar()
        for i, (label, var) in enumerate([('Race date (YYYY-MM-DD)', self.card_date), ('Racecourse', self.card_course), ('Race numbers (optional)', self.card_races)]):
            ttk.Label(form, text=label).grid(row=i, column=0, sticky='w', padx=(0,12), pady=6)
            widget = ttk.Combobox(form, textvariable=var, values=('ST','HV'), state='readonly', width=20) if i == 1 else ttk.Entry(form, textvariable=var, width=23)
            widget.grid(row=i, column=1, sticky='w')
        ttk.Label(form, text='ST = Sha Tin; HV = Happy Valley').grid(row=1,column=2,sticky='w',padx=10)
        ttk.Label(form, text='Blank = ST 1–11 / HV 1–9; or enter 1-9').grid(row=2,column=2,sticky='w',padx=10)
        controls = ttk.Frame(card)
        controls.pack(anchor='w', pady=12)
        self.button(controls, 'Scrape race card', self.run_card)
        self.build_calendar_controls(card)
        ttk.Label(card, text='Writes to future_races. Historical results and master dates are not changed.').pack(anchor='w')
        self.build_model_tabs(tabs)
        self.build_live_tab(tabs)
        self.build_confidence_tab(tabs)
        self.build_patreon_tab(tabs)
        self.log_window = None
        self.expanded_log = None
        self.layout_file = BASE / 'outputs' / 'gui_layout_v6_fix2.json'
        self.desired_log_height = 270
        self.log_panel = ttk.Frame(self.split, height=270)
        self.log_panel.grid(row=2, column=0, sticky='nsew')
        self.log_panel.pack_propagate(False)
        log_header = ttk.Frame(self.log_panel)
        log_header.pack(fill='x', pady=(4,4))
        ttk.Label(log_header,text='Activity log',font=('Segoe UI',11,'bold')).pack(side='left')
        ttk.Button(log_header,text='Clear log',command=self.clear_log).pack(side='right')
        ttk.Button(log_header,text='Expand log',command=self.expand_log).pack(side='right',padx=(0,6))
        log_frame = ttk.Frame(self.log_panel)
        log_frame.pack(fill='both',expand=True)
        self.log = tk.Text(log_frame,height=15,wrap='word',bg='#182332',fg='#e5edf5',font=('Consolas',10),state='disabled')
        sb2=ttk.Scrollbar(log_frame,command=self.log.yview)
        self.log.configure(yscrollcommand=sb2.set)
        self.log.pack(side='left',fill='both',expand=True)
        sb2.pack(side='right',fill='y')
        self.split.bind('<Configure>', self.resize_log_panel)
        root.after_idle(self.restore_log_size)
        root.after_idle(self.load_latest_diagnostics)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100,self.poll)
        self.refresh()

    def restore_log_size(self):
        try:
            self.desired_log_height = max(145, int(json.loads(self.layout_file.read_text(encoding='utf-8'))['log_panel_height']))
        except (OSError, ValueError, TypeError, KeyError):
            self.desired_log_height = 270
        self.resize_log_panel()

    def resize_log_panel(self, event=None):
        height = self.split.winfo_height()
        if height <= 1: return
        # Reserve space for both panes; the log remains visible even on a small window.
        maximum = max(110, height - 210 - 9)
        actual = min(maximum, max(145, self.desired_log_height))
        if int(self.log_panel.cget('height')) != actual:
            self.log_panel.configure(height=actual)

    def start_log_drag(self, event):
        self.drag_start_y = event.y_root
        self.drag_start_height = self.log_panel.winfo_height()

    def drag_log(self, event):
        self.desired_log_height = max(145, min(max(145, self.split.winfo_height()-160), self.drag_start_height + self.drag_start_y - event.y_root))
        self.resize_log_panel()

    def save_log_size(self):
        try:
            self.layout_file.parent.mkdir(parents=True, exist_ok=True)
            self.layout_file.write_text(json.dumps({'log_panel_height': self.desired_log_height}), encoding='utf-8')
        except OSError:
            pass

    def expand_log(self):
        if self.log_window is not None and self.log_window.winfo_exists():
            self.log_window.deiconify(); self.log_window.lift(); return
        win = tk.Toplevel(self.root)
        self.log_window = win
        win.title('Horse Racing Manager V6 — Activity log')
        win.geometry('1000x550')
        win.minsize(400, 250)
        bar = ttk.Frame(win, padding=8); bar.pack(fill='x')
        ttk.Label(bar, text='Activity log (live)', font=('Segoe UI', 11, 'bold')).pack(side='left')
        ttk.Button(bar, text='Clear log', command=self.clear_log).pack(side='right')
        pane = ttk.Frame(win, padding=(8,0,8,8)); pane.pack(fill='both', expand=True)
        text = tk.Text(pane, wrap='word', bg='#182332', fg='#e5edf5', font=('Consolas',10))
        self.expanded_log = text
        scroll = ttk.Scrollbar(pane, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y'); text.pack(side='left', fill='both', expand=True)
        text.insert('1.0', self.log.get('1.0', 'end-1c'))
        text.configure(state='disabled'); text.see('end')
        win.protocol('WM_DELETE_WINDOW', self.close_expanded_log)

    def close_expanded_log(self):
        win = self.log_window
        self.log_window = self.expanded_log = None
        if win is not None and win.winfo_exists(): win.destroy()

    def log_views(self):
        yield self.log
        if self.expanded_log is not None and self.expanded_log.winfo_exists():
            yield self.expanded_log

    def append_log(self, value):
        for widget in self.log_views():
            widget.configure(state='normal')
            try:
                widget.insert('end', value+'\n'); widget.see('end')
            finally:
                widget.configure(state='disabled')

    def clear_log(self):
        # Runs on the Tk main thread; incoming worker messages continue normally.
        for widget in self.log_views():
            widget.configure(state='normal')
            try:
                widget.delete('1.0', 'end')
            finally:
                widget.configure(state='disabled')

    def button(self,parent,label,cmd):
        b=ttk.Button(parent,text=label,command=cmd)
        b.pack(side='left',padx=(0,6))
        self.buttons.append(b)

    def pick(self,event):
        sel=self.tree.selection()
        if len(sel)==1:
            self.date.set(self.tree.item(sel[0],'values')[1])

    def emit(self,msg): self.events.put(('log',str(msg)))

    def launch(self,fn,refresh_dates=True,label="Task"):
        if self.busy: return
        self.busy=True
        self.job_label=label
        self.started_at=time.monotonic()
        self.elapsed.set('Elapsed: 00:00:00')
        self.status.set(f'{label} — running…')
        self.progress.start(15)
        for b in self.buttons: b.configure(state='disabled')
        def worker():
            failed=False
            try:
                fn()
            except Exception as e:
                failed=True
                self.emit(f'ERROR: {e}')
            finally:
                if refresh_dates:
                    try: self.events.put(('rows',read_dates()))
                    except Exception as e:
                        failed=True
                        self.emit(f'Could not refresh dates: {e}')
                self.events.put(('done',failed))
        threading.Thread(target=worker,daemon=True).start()

    def refresh(self): self.launch(lambda: self.emit('Refreshing master race dates…'),label='Refresh master dates')

    def date_action(self,scrape):
        try:
            d=date.fromisoformat(self.date.get().strip())
            if d.isoformat()!=self.date.get().strip(): raise ValueError()
        except ValueError:
            messagebox.showerror('Invalid date','Enter a real date in YYYY-MM-DD format.')
            return
        if scrape and d>date.today():
            messagebox.showerror('Future date','Results cannot be scraped for a future date. Use Add date only.')
            return
        def action():
            conn=connect()
            try:
                with conn.cursor() as cur:
                    cur.execute('SELECT id FROM racedates WHERE DATE(RaceDate)=%s ORDER BY id LIMIT 1',(d,))
                    row=cur.fetchone()
                    if row: self.emit(f'{d} already registered (ID {row[0]})')
                    else:
                        cur.execute('INSERT INTO racedates (RaceDate) VALUES (%s)',(d,))
                        conn.commit()
                        self.emit(f'Saved {d} in master table (ID {cur.lastrowid})')
            finally: conn.close()
            if scrape: self.scrape_dates([d.isoformat()])
        self.launch(action)

    def selected(self):
        dates=[self.tree.item(i,'values')[1] for i in self.tree.selection()]
        if not dates: return messagebox.showinfo('Select dates','Select one or more rows in the table first.')
        self.launch(lambda:self.scrape_dates(sorted(set(dates))))

    def recover(self,all_dates):
        label='all registered past dates' if all_dates else 'registered dates with zero result rows'
        if not messagebox.askyesno('Confirm recovery',f'Scrape {label}? Existing data will not be deleted. This may involve many HKJC requests.'): return
        def action():
            dates=sorted({str(r[1])[:10] for r in read_dates() if (all_dates or r[2]==0) and str(r[1])[:10]<=date.today().isoformat()})
            self.scrape_dates(dates)
        self.launch(action)

    def scrape_dates(self,dates):
        if not SCRAPER.is_file(): raise FileNotFoundError(SCRAPER)
        failed=0
        for i,d in enumerate(dates,1):
            if d>date.today().isoformat():
                self.emit(f'Skipping future date {d}')
                continue
            self.emit(f'--- Meeting {i}/{len(dates)}: {d} ---')
            env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1')
            flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
            with subprocess.Popen([sys.executable,'-u',str(SCRAPER),'--date',d],cwd=BASE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=flags) as proc:
                for line in proc.stdout: self.emit(line.rstrip())
                if proc.wait()!=0:
                    failed+=1
                    self.emit(f'Scraper exited with error for {d}')
        self.emit(f'Batch ended: {len(dates)} date(s) selected; {failed} subprocess error(s). Review skipped races and stored counts; completeness is not guaranteed.')
        self.evaluate_live_worker()

    def run_card(self):
        d = self.card_date.get().strip()
        course = self.card_course.get()
        races = self.card_races.get().strip()
        try:
            if date.fromisoformat(d).isoformat() != d: raise ValueError()
            if races:
                import re
                if not re.fullmatch(r'[1-9][0-9]?(?:-[1-9][0-9]?)?', races): raise ValueError()
                nums = list(map(int, races.split('-')))
                if not 1 <= nums[0] <= nums[-1] <= 12: raise ValueError()
        except ValueError:
            return messagebox.showerror('Invalid input', 'Enter YYYY-MM-DD and optionally a race number or range (1–12).')
        def action():
            script = BASE / 'scrape_race_card.py'
            if not script.is_file(): raise FileNotFoundError(script)
            args = [sys.executable, '-u', str(script), '--date', d, '--course', course, '--headless']
            if races: args += ['--races', races]
            self.emit(f'--- Race card: {d} {course} ---')
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            with subprocess.Popen(args, cwd=BASE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
                for line in proc.stdout: self.emit(line.rstrip())
                self.emit(f'Race card process exited with code {proc.wait()}. Review extracted rows and warnings.')
        self.launch(action)

    def build_calendar_controls(self, card):
        box = ttk.LabelFrame(card, text='HK local meeting assistant — official PDF', padding=6)
        box.pack(fill='x', pady=(6,0))
        row = ttk.Frame(box); row.pack(fill='x')
        self.button(row,'Import official PDF',self.download_calendar)
        self.button(row,'Update & load next meeting',lambda:self.detect_calendar_card(True))
        row2 = ttk.Frame(box); row2.pack(fill='x',pady=(3,0))
        self.button(row2,'Check selected meeting PDF',lambda:self.detect_calendar_card(False))
        self.calendar_info = tk.StringVar(value='Import a recent Raceform PDF first. ST/HV only; no automatic scraping.')
        ttk.Label(box,textvariable=self.calendar_info,wraplength=680).pack(anchor='w',pady=(4,0))

    def download_calendar(self):
        if self.busy: return
        from tkinter import filedialog
        path=filedialog.askopenfilename(title='Select official HKJC Raceform PDF',filetypes=[('PDF files','*.pdf')])
        if not path: return
        if not messagebox.askyesno('Import local fixtures','Validate this official PDF and update independent race_meetings and PDF import history tables? Past fixtures remain unchanged; missing future meetings are marked review. No scraper runs.'):
            return
        self.calendar_info.set('Validating selected PDF; see Activity log.')
        def action():
            import race_calendar as rc
            data=Path(path).read_bytes()
            report=rc.parse_pdf(data)
            self.emit(f"PDF {report['day']} {report['course']}, {report['count']} races; {len(report['fixtures'])} future fixtures; version {report['version']}")
            saved=rc.archive(data,report)
            diff=rc.save_pdf(connect,report)
            self.emit('PDF archive: '+str(saved)); self.emit('Calendar changes: '+json.dumps(diff,ensure_ascii=False))
            for d,c in report['fixtures']: self.emit(f'{d} {c}')
            self.events.put(('calendar_info',f"Imported {len(report['fixtures'])} future local meetings. Review changes in log."))
        self.launch(action,refresh_dates=False,label='Download local fixtures')

    def detect_calendar_card(self, use_next):
        if self.busy: return
        day,course=self.card_date.get().strip(),self.card_course.get()
        if not use_next:
            try:
                if date.fromisoformat(day).isoformat()!=day or course not in ('ST','HV'): raise ValueError()
            except ValueError:
                return messagebox.showerror('Invalid meeting','Select a valid local date and ST/HV first.')
        if not messagebox.askyesno('Check official PDF','Download and validate the meeting PDF, update the independent calendar tables, and fill the existing Race Card fields? No scraper runs.'):
            return
        self.calendar_info.set('Checking official PDF. Existing fields remain unchanged unless successful.')
        def action():
            import race_calendar as rc
            d,c=rc.next_meeting(connect) if use_next else (day,course)
            self.emit('PDF source: '+rc.pdf_url(d))
            data=rc.download(d)
            report=rc.parse_pdf(data,d,c)
            saved=rc.archive(data,report)
            diff=rc.save_pdf(connect,report)
            self.emit('PDF archive: '+str(saved)); self.emit('Calendar changes: '+json.dumps(diff,ensure_ascii=False))
            count=report['count']
            self.events.put(('calendar_fill',(d,c,count)))
            self.emit(f'Official PDF validated: {d} {c}, 1-{count}. Review fields and log before using original Scrape race card button.')
        self.launch(action,refresh_dates=False,label='Check local race card')

    def build_model_tabs(self,tabs):
        train=ttk.Frame(tabs,padding=12); back=ttk.Frame(tabs,padding=12); pred=ttk.Frame(tabs,padding=12)
        tabs.add(train,text='Model Training'); tabs.add(back,text='Backtest'); tabs.add(pred,text='Prediction')
        self.windows=tk.StringVar(value='2,3,5,10,0'); self.trees=tk.StringVar(value='350')
        self.val_start=tk.StringVar(value='2024-01-01'); self.test_start=tk.StringVar(value='2026-01-01'); self.end_date=tk.StringVar()
        ttk.Label(train,text='V5 fundamental model (no betting odds)',font=('Segoe UI',16,'bold')).pack(anchor='w')
        f=ttk.Frame(train); f.pack(anchor='w',pady=8)
        for i,(label,var) in enumerate([('Training windows (years; 0 = all)',self.windows),('Trees',self.trees),('Validation start',self.val_start),('Test start',self.test_start),('Historical end date (optional)',self.end_date)]):
            ttk.Label(f,text=label).grid(row=i,column=0,sticky='w',padx=(0,12),pady=3); ttk.Entry(f,textvariable=var,width=25).grid(row=i,column=1,sticky='w')
        b=ttk.Frame(train); b.pack(anchor='w'); self.button(b,'Data audit',lambda:self.model_job('data_audit_v5.py',[])); self.button(b,'Quick test',lambda:self.run_training(True)); self.button(b,'Train full model',lambda:self.run_training(False))
        ttk.Label(train,text='Quick test uses 5 years and 50 trees; both runs save models to outputs/v5.').pack(anchor='w',pady=8)
        ttk.Label(back,text='Saved out-of-sample evaluation',font=('Segoe UI',16,'bold')).pack(anchor='w')
        b=ttk.Frame(back); b.pack(anchor='w',pady=8); self.button(b,'View backtest',lambda:self.model_job('backtest_v5.py',[])); self.button(b,'Refresh metrics',self.refresh_metrics); self.button(b,'Jockey ablation',self.run_ablation); self.button(b,'V5.2 research',self.run_research)
        research_buttons=ttk.Frame(back); research_buttons.pack(anchor='w',pady=4)
        self.button(research_buttons,'V5.3 research',self.run_research53); self.button(research_buttons,'Research dashboard',self.research_dashboard)
        self.button(research_buttons,'V6 place research',lambda:self.model_job('research_v6.py',['--validation-start',self.val_start.get(),'--test-start',self.test_start.get(),'--trees',self.trees.get()]))
        self.metric_tree=ttk.Treeview(back,columns=('model','races','winner','place','precision','ndcg','brier'),show='headings',height=5)
        for key,label,width in [('model','Model',170),('races','Races',65),('winner','Winner',75),('place','Top pick places',105),('precision','Precision@3',95),('ndcg','NDCG@3',85),('brier','Brier',75)]:
            self.metric_tree.heading(key,text=label); self.metric_tree.column(key,width=width,anchor='center')
        self.metric_tree.pack(fill='both',expand=True); self.metric_note=tk.StringVar(value='Train the model first, then refresh metrics.'); ttk.Label(back,textvariable=self.metric_note).pack(anchor='w')
        ttk.Label(pred,text='Predict selected race meeting',font=('Segoe UI',16,'bold')).pack(anchor='w')
        self.pred_date=tk.StringVar(); self.pred_course=tk.StringVar(value='HV'); self.write_db=tk.BooleanVar(value=True)
        f=ttk.Frame(pred); f.pack(anchor='w',pady=3)
        ttk.Label(f,text='Race date (YYYY-MM-DD)').grid(row=0,column=0,sticky='w',padx=4,pady=2); ttk.Entry(f,textvariable=self.pred_date,width=15).grid(row=0,column=1)
        ttk.Label(f,text='Course').grid(row=0,column=2,sticky='w',padx=8,pady=2); ttk.Combobox(f,textvariable=self.pred_course,values=('ST','HV','ALL'),state='readonly',width=8).grid(row=0,column=3)
        ttk.Checkbutton(pred,text='Write to future_predictions_v5 (V4 remains untouched)',variable=self.write_db).pack(anchor='w')
        b=ttk.Frame(pred); b.pack(anchor='w',pady=3); self.button(b,'Use race card selection',self.copy_card); self.button(b,'Run prediction',self.run_prediction); self.button(b,'Open output folder',self.open_outputs)
        ttk.Label(pred,text='Production rankings unchanged. Adjusted probabilities are experimental.').pack(anchor='w')
        diag_controls=ttk.Frame(pred); diag_controls.pack(anchor='w',pady=(4,2))
        self.button(diag_controls,'Refresh prediction diagnostics',self.refresh_diagnostics)
        self.button(diag_controls,'Export diagnostics CSV',self.export_diagnostics)
        self.button(diag_controls,'Open diagnostic CSV folder',self.open_diagnostic_folder)
        clean_controls=ttk.Frame(pred); clean_controls.pack(anchor='w',pady=(2,2))
        self.export_clean_csv=tk.BooleanVar(value=False)
        ttk.Checkbutton(clean_controls,text='Also export clean member CSV',variable=self.export_clean_csv).pack(side='left',padx=(0,8))
        self.button(clean_controls,'Open clean CSV folder',self.open_clean_diagnostic_folder)
        self.diag_note=tk.StringVar(value='Run a prediction to create a diagnostic snapshot.')
        ttk.Label(pred,textvariable=self.diag_note,wraplength=850).pack(anchor='w')
        cols=('course','race','horse','p','adjusted','gap','agreement','n','rate')
        diag_table=ttk.Frame(pred); diag_table.pack(fill='both',expand=True)
        self.diag_tree=ttk.Treeview(diag_table,columns=cols,show='headings',height=3)
        for k,l,w in zip(cols,['Course','Race','First-ranked horse','Probability','Adjusted','Gap','Agreement','Hist. n','Hist. rate'],[50,45,150,85,80,70,85,65,75]):
            self.diag_tree.heading(k,text=l); self.diag_tree.column(k,width=w,anchor='center')
        self.diag_tree.pack(side='left',fill='both',expand=True)
        diag_scroll=ttk.Scrollbar(diag_table,orient='vertical',command=self.diag_tree.yview)
        diag_scroll.pack(side='right',fill='y')
        self.diag_tree.configure(yscrollcommand=diag_scroll.set)

    def diagnostic_paths(self):
        return sorted((BASE/'outputs/prediction_diagnostics_v551').glob('*.csv'),key=lambda p:p.stat().st_mtime_ns,reverse=True)

    def load_latest_diagnostics(self):
        """Load an existing meeting after startup; no prediction or DB writes."""
        try:
            import pandas as pd
            for path in self.diagnostic_paths():
                try:
                    d=pd.read_csv(path)
                    diagnostic_summary(d)
                    days=d.race_date.astype(str).str[:10].unique()
                    courses=d.course_raw.unique()
                    if len(days)!=1: continue
                    self.pred_date.set(str(days[0]))
                    self.pred_course.set(str(courses[0]) if len(courses)==1 else 'ALL')
                    self.refresh_diagnostics()
                    return
                except Exception as exc:
                    self.append_log(f'Skipping unreadable diagnostic snapshot {path.name}: {exc}')
        except Exception as exc:
            self.append_log('Cannot load saved diagnostics: '+str(exc))

    def summary_target(self, summary, path):
        days=summary.race_date.astype(str).str[:10].unique()
        courses=summary.course_raw.unique()
        if len(days)!=1: raise ValueError('Snapshot contains multiple meeting dates.')
        course=str(courses[0]) if len(courses)==1 else 'ALL'
        return BASE/'outputs'/'prediction_diagnostic_summaries'/f'diagnostic_summary_{days[0]}_{course}_{path.stem}.csv'

    def save_summary(self, summary, target):
        # A locked Excel file must not block the export. Never overwrite other runs.
        try:
            path=write_diagnostic_summary(summary,target)
        except PermissionError:
            import uuid
            path=write_diagnostic_summary(summary,target.with_name(target.stem+'_'+uuid.uuid4().hex[:8]+'.csv'))
        self.append_log('Saved diagnostic summary: '+str(path))
        return path

    def refresh_diagnostics(self):
        import pandas as pd
        self.diag_tree.delete(*self.diag_tree.get_children())
        try:
            day=self.pred_date.get().strip(); course=self.pred_course.get()
            for path in self.diagnostic_paths():
                d=pd.read_csv(path)
                if not len(d) or not d.race_date.astype(str).str[:10].eq(day).all(): continue
                if course!='ALL': d=d[d.course_raw.eq(course)]
                if d.empty: continue
                summary=diagnostic_summary(d)
                for r in summary.itertuples():
                    def pct(v): return '—' if pd.isna(v) else f'{v:.1f}%'
                    self.diag_tree.insert('','end',values=(r.course_raw,r.race_no,r.horse,pct(r.probability_pct),pct(r.adjusted_probability_pct),pct(r.gap_pp),r.agreement,'—' if pd.isna(r.historical_n) else int(r.historical_n),pct(r.historical_hit_rate_pct)))
                target=self.summary_target(summary,path)
                note='Snapshot '+str(d.predicted_at_utc.iloc[0])+' | Historical rates exploratory.'
                try:
                    if not target.exists(): target=self.save_summary(summary,target)
                    self.diag_note.set(note+' | CSV: '+target.name)
                except Exception as exc:
                    self.diag_note.set(note+' | CSV export failed; see log.')
                    self.append_log('Diagnostic summary export warning: '+str(exc))
                return summary,target
            self.diag_note.set('No saved diagnostic snapshot for selected meeting. Check date and course.')
        except Exception as exc:
            self.diag_note.set('Cannot read diagnostics: '+str(exc))
            self.append_log('Cannot read diagnostics: '+str(exc))
        return None

    def auto_export_diagnostics(self, snapshot_path):
        if not snapshot_path:
            self.append_log('No new diagnostic snapshot reported; no new-run summary exported.')
            return
        try:
            import pandas as pd
            path=Path(snapshot_path)
            if not path.is_absolute(): path=BASE/path
            path=path.resolve()
            expected=(BASE/'outputs'/'prediction_diagnostics_v551').resolve()
            if path.parent!=expected or path.suffix.lower()!='.csv':
                raise ValueError('Unexpected diagnostic snapshot location.')
            summary=diagnostic_summary(pd.read_csv(path))
            target=self.summary_target(summary,path)
            if not target.exists(): self.save_summary(summary,target)
            else: self.append_log('Diagnostic summary already saved: '+str(target))
            if self.export_clean_csv.get(): self.save_clean_summary(summary)
        except Exception as exc:
            self.append_log('Diagnostic summary export warning: '+str(exc))

    def export_diagnostics(self):
        result=self.refresh_diagnostics()
        if result is None:
            messagebox.showinfo('Export diagnostics','Select a race date and course with a saved diagnostic snapshot.',parent=self.root)
            return
        summary,target=result
        try:
            if not target.exists(): target=self.save_summary(summary,target)
            self.append_log('Diagnostic CSV available: '+str(target))
            clean_target=self.save_clean_summary(summary) if self.export_clean_csv.get() else None
            detail=f'Internal CSV ({len(summary)} races):\n{target}'
            if clean_target is not None: detail+=f'\n\nClean member CSV:\n{clean_target}'
            messagebox.showinfo('Export diagnostics',detail,parent=self.root)
        except Exception as exc:
            messagebox.showerror('Export diagnostics',f'Cannot save CSV: {exc}',parent=self.root)

    def save_clean_summary(self, summary):
        clean=clean_diagnostic_summary(summary)
        target=clean_diagnostic_target(summary,BASE/'outputs'/'prediction_diagnostic_clean')
        # Never overwrite a different published snapshot, even on timestamp collision.
        if target.exists():
            import pandas as pd
            try:
                existing=pd.read_csv(target,encoding='utf-8-sig')
                pd.testing.assert_frame_equal(existing,clean,check_dtype=False,rtol=0,atol=5.1e-9)
                self.append_log('Clean member CSV already saved: '+str(target))
                return target
            except (AssertionError, OSError, ValueError):
                import uuid
                target=target.with_name(target.stem+'_'+uuid.uuid4().hex[:8]+'.csv')
        path=self.save_summary(clean,target)
        self.append_log('Clean member CSV: '+str(path))
        return path

    def open_clean_diagnostic_folder(self):
        path=BASE/'outputs'/'prediction_diagnostic_clean'
        try:
            path.mkdir(parents=True,exist_ok=True)
            if sys.platform=='win32': os.startfile(str(path))
            else: subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(path)])
        except OSError as exc: messagebox.showerror('Open clean CSV folder',str(exc),parent=self.root)

    def open_diagnostic_folder(self):
        path=BASE/'outputs'/'prediction_diagnostic_summaries'
        try:
            path.mkdir(parents=True,exist_ok=True)
            if sys.platform=='win32': os.startfile(str(path))
            else: subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(path)])
        except OSError as exc: messagebox.showerror('Open diagnostic folder',str(exc),parent=self.root)

    def build_live_tab(self,tabs):
        live=ttk.Frame(tabs,padding=12); tabs.add(live,text='Prediction History')
        ttk.Label(live,text='Live prediction history',font=('Segoe UI',16,'bold')).pack(anchor='w')
        ttk.Label(live,text='Latest snapshot before official scheduled start; HK midnight fallback if time unavailable.').pack(anchor='w')
        b=ttk.Frame(live); b.pack(anchor='w',pady=6)
        self.button(b,'Evaluate completed races',lambda:self.model_job('prediction_history_v54.py',[]))
        self.button(b,'Refresh saved report',self.refresh_live)
        self.button(b,'Open history reports',self.open_live)
        self.button(b,'Compare diagnostics',lambda:self.model_job('diagnostics_v551.py',[]))
        self.live_note=tk.StringVar(value='No saved live evaluation yet.')
        ttk.Label(live,textvariable=self.live_note,wraplength=850).pack(anchor='w',pady=4)
        cols=('date','course','race','runs','status','winner','place','precision')
        pane=ttk.Frame(live); pane.pack(fill='both',expand=True)
        self.live_tree=ttk.Treeview(pane,columns=cols,show='headings',height=6)
        scroll=ttk.Scrollbar(pane,orient='vertical',command=self.live_tree.yview); self.live_tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y'); self.live_tree.pack(side='left',fill='both',expand=True)
        for key,label,width in zip(cols,['Date','Course','Race','Runs','Status','Winner','Top pick place','Precision@3'],[95,55,45,45,205,65,90,85]):
            self.live_tree.heading(key,text=label); self.live_tree.column(key,width=width,anchor='center')
        self.refresh_live()

    def build_confidence_tab(self,tabs):
        pane=ttk.Frame(tabs,padding=12); tabs.add(pane,text='Confidence')
        ttk.Label(pane,text='Historical confidence diagnostics',font=('Segoe UI',16,'bold')).pack(anchor='w')
        ttk.Label(pane,text='Exploratory historical statistics; not a validated selection rule.',wraplength=800).pack(anchor='w')
        bar=ttk.Frame(pane); bar.pack(anchor='w',pady=5)
        self.button(bar,'Run confidence analysis',lambda:self.model_job('confidence_v55.py',[]))
        self.button(bar,'Refresh report',self.refresh_confidence)
        self.conf_scope=tk.StringVar(value='probability')
        w=ttk.Combobox(bar,textvariable=self.conf_scope,values=('probability','gap','agreement','course','surface','distance','class','overall'),state='readonly',width=15); w.pack(side='left'); w.bind('<<ComboboxSelected>>',lambda e:self.refresh_confidence())
        self.conf_note=tk.StringVar(value='Run V5.3 research first.'); ttk.Label(pane,textvariable=self.conf_note,wraplength=850).pack(anchor='w')
        cols=('period','band','n','hits','rate','mean')
        self.conf_tree=ttk.Treeview(pane,columns=cols,show='headings',height=8)
        for k,l,w in zip(cols,['Year','Group','Races','Hits','Hit rate','Mean probability'],[65,155,75,75,95,125]):
            self.conf_tree.heading(k,text=l); self.conf_tree.column(k,width=w,anchor='center')
        self.conf_tree.pack(fill='both',expand=True); self.refresh_confidence()

    def build_patreon_tab(self, tabs):
        pane = ttk.Frame(tabs, padding=8)
        tabs.add(pane, text='Patreon Reporting')
        ttk.Label(pane, text='Patreon Reporting', font=('Segoe UI', 15, 'bold')).pack(anchor='w')
        cutoff = ttk.Frame(pane); cutoff.pack(fill='x', pady=(4, 2))
        self.patreon_before = tk.StringVar(value='')
        ttk.Label(cutoff, text='Before (HK date, exclusive):').pack(side='left', padx=(0, 6))
        ttk.Entry(cutoff, textvariable=self.patreon_before, width=13).pack(side='left', padx=(0, 6))
        ttk.Label(cutoff, text='Blank = exclude today (HK).').pack(side='left')
        row = ttk.Frame(pane); row.pack(fill='x', pady=2)
        self.button(row, 'Run Data Audit', lambda: self.run_patreon_job('audit'))
        self.button(row, 'Run Analytics', lambda: self.run_patreon_job('analytics'))
        row = ttk.Frame(pane); row.pack(fill='x', pady=2)
        self.button(row, 'Export ChatGPT Report', lambda: self.run_patreon_job('report'))
        self.button(row, 'Generate Article Packs', lambda: self.run_patreon_job('posts'))
        row = ttk.Frame(pane); row.pack(fill='x', pady=2)
        self.button(row, 'Open latest Audit folder', lambda: self.open_patreon_folder('audit'))
        self.button(row, 'Open latest Analytics folder', lambda: self.open_patreon_folder('analytics'))
        ttk.Label(pane, text='Audit/Analytics use the cutoff above. Export/Articles use their existing saved-run defaults.').pack(anchor='w', pady=(3,0))
        ttk.Label(pane, text='Review the Activity log. Structural PASS is not official verification; nothing is published.').pack(anchor='w')

    def open_patreon_folder(self, kind):
        """Browse the newest timestamped run, including failed/incomplete runs."""
        if self.busy:
            return
        if kind not in ('audit', 'analytics'):
            raise ValueError('Unknown reporting folder')
        parent = BASE / 'outputs' / 'patreon' / kind
        try:
            parent.mkdir(parents=True, exist_ok=True)
            runs = []
            for path in parent.iterdir():
                if not path.is_dir() or len(path.name) != 22:
                    continue
                try:
                    stamp = datetime.strptime(path.name, '%Y%m%dT%H%M%S%fZ')
                except ValueError:
                    continue
                if stamp.strftime('%Y%m%dT%H%M%S%fZ') == path.name:
                    runs.append((stamp, path))
            target = max(runs, key=lambda item: item[0])[1] if runs else parent
            if sys.platform == 'win32':
                os.startfile(str(target))
            else:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(target)])
            if not runs:
                self.append_log('No timestamped ' + kind + ' run yet; opened output root.')
            self.append_log('Opened ' + kind + ' folder: ' + str(target))
        except OSError as exc:
            messagebox.showerror('Open reporting folder', str(exc), parent=self.root)

    def run_patreon_job(self, job):
        if self.busy:
            return
        script, label = {
            'audit': ('patreon_data_audit.py', 'Patreon Data Audit'),
            'analytics': ('patreon_analytics.py', 'Patreon Analytics'),
            'report': ('patreon_chatgpt_report.py', 'ChatGPT Report Export'),
            'posts': ('patreon_posts.py', 'Patreon Article Packs'),
        }[job]
        args = []
        if job in ('audit', 'analytics'):
            before = self.patreon_before.get().strip()
            if before:
                try:
                    cutoff = date.fromisoformat(before)
                    if cutoff.isoformat() != before:
                        raise ValueError('Use YYYY-MM-DD')
                except ValueError:
                    messagebox.showerror('Invalid cutoff', 'Enter a valid date (YYYY-MM-DD), or leave blank.', parent=self.root)
                    return
                today_hk = datetime.now(timezone(timedelta(hours=8))).date()
                if cutoff > today_hk:
                    if not messagebox.askyesno('Include recent races?',
                        'This cutoff includes Hong Kong today or later. Confirm all included race results are complete and stored. Continue?', parent=self.root):
                        return
                args = ['--before', before]
        def action():
            path = BASE / 'patreon_reporting' / script
            if not path.is_file():
                raise FileNotFoundError(path)
            # Match the BAT's preferred Windows Python 3.9; otherwise use the GUI interpreter.
            interpreter = sys.executable
            local = os.environ.get('LOCALAPPDATA')
            if sys.platform == 'win32' and local:
                preferred = Path(local) / 'Programs' / 'Python' / 'Python39' / 'python.exe'
                if preferred.is_file():
                    interpreter = str(preferred)
            self.emit('--- ' + label + ' ---')
            self.emit('Python: ' + interpreter)
            self.emit(str(path) + (' ' + ' '.join(args) if args else ' (default arguments)'))
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            with subprocess.Popen([interpreter, '-u', str(path), *args], cwd=BASE, env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding='utf-8', errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
                for line in proc.stdout:
                    self.emit(line.rstrip())
                code = proc.wait()
            if code:
                detail = {
                    ('audit', 2): 'Structural gate failed; review audit output.',
                    ('analytics', 2): 'Structural gate failed; no analytical charts generated.',
                    ('analytics', 3): 'Statistics saved but chart generation failed.',
                    ('analytics', 4): 'Analytics saved but ChatGPT report export failed.',
                }.get((job, code), 'See the preceding output for details.')
                raise RuntimeError(f'{label} exited with code {code}. {detail}')
            self.emit(f'Completed: {label}. Review saved output before use.')
        self.launch(action, refresh_dates=False, label=label)

    def refresh_confidence(self):
        import csv
        paths=list((BASE/'outputs/confidence_v55').glob('*/confidence.csv'))
        if not paths: return
        path=max(paths,key=lambda x:x.stat().st_mtime)
        self.conf_tree.delete(*self.conf_tree.get_children())
        with path.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['scope']=='first ranked' and r['dimension']==self.conf_scope.get():
                    self.conf_tree.insert('','end',values=(r['period'],r['band'],r['n'],r['hits'],f"{float(r['hit_rate']):.1%}",f"{float(r['mean_probability']):.1%}"))
        self.conf_note.set('Saved report: '+str(path.parent.name)+' | First-ranked horses only')

    def refresh_live(self):
        import csv
        folder=BASE/'outputs/live_history'
        candidates=list(folder.glob('race_evaluation*.csv'))
        if not candidates: return
        path=max(candidates,key=lambda p:p.stat().st_mtime_ns)
        try:
            with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
            self.live_tree.delete(*self.live_tree.get_children())
            valid=[r for r in rows if r.get('status')=='Evaluated']
            def pct(r,k): return f"{float(r[k]):.1%}" if r.get(k) else '—'
            for r in sorted(rows,key=lambda r:(r['race_date'],r['course_raw'],int(r['race_no'])),reverse=True):
                self.live_tree.insert('','end',values=(r['race_date'],r['course_raw'],r['race_no'],r['runs'],r['status'],pct(r,'winner_accuracy'),pct(r,'top_pick_top3'),pct(r,'precision_at_3')))
            if valid:
                parts=[f"{label}: {sum(float(r[k]) for r in valid)/len(valid):.1%}" for k,label in [('winner_accuracy','Winner'),('top_pick_top3','Top pick places'),('precision_at_3','Precision@3')]]
                self.live_note.set(f'{len(valid)} evaluated / {len(rows)} archived races | '+' | '.join(parts))
            else: self.live_note.set(f'{len(rows)} archived races; none eligible and complete yet.')
        except Exception as e: self.live_note.set(f'Cannot read saved report: {e}')

    def open_live(self):
        path=BASE/'outputs/live_history'; path.mkdir(parents=True,exist_ok=True)
        try:
            if sys.platform=='win32': os.startfile(path)
            else: subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(path)])
        except OSError as e: messagebox.showerror('Open history reports',str(e))

    def evaluate_live_worker(self):
        try:
            from prediction_history_v54 import run_evaluation
            from model_common_v5 import database
            engine=database()
            try: report=run_evaluation(engine)
            finally: engine.dispose()
            self.emit(f'Live history refreshed: {len(report)} archived races.')
            self.events.put(('live',None))
        except Exception as e: self.emit(f'Live history refresh warning: {e}')

    def run_research53(self):
        self.model_job('research_v53.py',['--validation-start',self.val_start.get(),'--test-start',self.test_start.get(),'--trees',self.trees.get()])

    def research_dashboard(self):
        import csv
        root=BASE/'outputs/v53_research'
        sessions=sorted(p.parent for p in root.glob('*/summary.csv') if (p.parent/'settings.json').exists())
        if not sessions: return messagebox.showinfo('Research dashboard','Run V5.3 research first.')
        win=tk.Toplevel(self.root if hasattr(self,'root') else None); win.title('V5.3 research dashboard'); win.geometry('920x500')
        session=tk.StringVar(value=sessions[-1].name); dim=tk.StringVar(value='All races'); category=tk.StringVar()
        bar=ttk.Frame(win); bar.pack(fill='x',padx=10,pady=10)
        sc=ttk.Combobox(bar,textvariable=session,values=[p.name for p in sessions],state='readonly',width=27); sc.pack(side='left')
        dc=ttk.Combobox(bar,textvariable=dim,values=['All races','course','f_surface','f_distance','f_class_number'],state='readonly',width=20); dc.pack(side='left',padx=5)
        cc=ttk.Combobox(bar,textvariable=category,state='readonly',width=15); cc.pack(side='left')
        cols=('experiment','races','winner_accuracy','top_pick_top3','precision_at_3','brier','log_loss')
        tree=ttk.Treeview(win,columns=cols,show='headings'); tree.pack(fill='both',expand=True,padx=10)
        for c in cols: tree.heading(c,text=c.replace('_',' ')); tree.column(c,width=120,anchor='center')
        note=tk.StringVar(); ttk.Label(win,textvariable=note,wraplength=880).pack(pady=8)
        def refresh(event=None):
            path=root/session.get(); name='summary.csv' if dim.get()=='All races' else 'race_breakdown.csv'
            with (path/name).open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
            if dim.get()!='All races':
                rows=[r for r in rows if r['dimension']==dim.get()]; choices=sorted(set(r['category'] for r in rows)); cc['values']=choices
                if category.get() not in choices: category.set(choices[0] if choices else '')
                rows=[r for r in rows if r['category']==category.get()]
            else: cc['values']=[]; category.set('')
            tree.delete(*tree.get_children())
            for r in sorted(rows,key=lambda r:float(r['precision_at_3']),reverse=True):
                vals=[r['experiment'],r['races']]+[f"{float(r[c]):.2%}" for c in cols[2:5]]+[f"{float(r[c]):.5f}" if r.get(c) else 'N/A' for c in cols[5:]]; tree.insert('','end',values=vals)
            note.set('Research only; ranker and ensemble scores are not probabilities. '+str(path))
        for widget in (sc,dc,cc): widget.bind('<<ComboboxSelected>>',refresh)
        refresh()

    def run_research(self):
        self.model_job('research_v52.py',['--validation-start',self.val_start.get(),'--test-start',self.test_start.get(),'--trees',self.trees.get()])

    def run_ablation(self):
        self.model_job('jockey_ablation_v51.py',['--validation-start',self.val_start.get(),'--test-start',self.test_start.get(),'--trees',self.trees.get()])

    def model_job(self,script,args):
        def action():
            path=BASE/script
            if not path.is_file(): raise FileNotFoundError(path)
            self.emit('--- '+script+' '+ ' '.join(args)+' ---')
            env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1')
            diagnostic_path=None
            with subprocess.Popen([sys.executable,'-u',str(path),*args],cwd=BASE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
                for line in proc.stdout:
                    line=line.rstrip()
                    self.emit(line)
                    if script=='future_race_prediction_v5.py' and line.startswith('Saved prediction diagnostics:'):
                        diagnostic_path=line.partition(':')[2].strip()
                code=proc.wait()
            if code: raise RuntimeError(f'{script} exited with code {code}')
            self.emit(f'Completed: {script}')
            if script in ('train_model_v5.py','backtest_v5.py'): self.events.put(('metrics',None))
            if script=='confidence_v55.py': self.events.put(('confidence',None))
            if script=='prediction_history_v54.py': self.events.put(('live',None))
            if script=='future_race_prediction_v5.py':
                self.events.put(('diagnostics',diagnostic_path))
                if '--write-db' in args: self.evaluate_live_worker()
        self.launch(action,refresh_dates=False,label={'train_model_v5.py':'Model training','data_audit_v5.py':'Data audit','backtest_v5.py':'Backtest','future_race_prediction_v5.py':'Prediction'}.get(script,script))

    def run_training(self,quick):
        try:
            windows='5' if quick else self.windows.get().strip(); trees=50 if quick else int(self.trees.get())
            if trees<1 or any(int(x)<0 for x in windows.split(',')): raise ValueError()
            v=self.val_start.get().strip(); t=self.test_start.get().strip(); end=self.end_date.get().strip()
            if date.fromisoformat(v)>=date.fromisoformat(t): raise ValueError()
            if end and date.fromisoformat(end)<date.fromisoformat(t): raise ValueError()
        except ValueError: return messagebox.showerror('Invalid training settings','Use nonnegative window years, positive trees and chronological ISO dates.')
        if not messagebox.askyesno('Train model','This run replaces saved V5 models and evaluation files. Continue?'): return
        args=['--windows',windows,'--trees',str(trees),'--validation-start',v,'--test-start',t]
        if end: args+=['--end-date',end]
        self.model_job('train_model_v5.py',args)

    def refresh_metrics(self):
        import json
        try: report=json.loads((BASE/'outputs/v5/backtest.json').read_text())
        except Exception as e: self.metric_note.set(f'No readable backtest: {e}'); return
        self.metric_tree.delete(*self.metric_tree.get_children())
        for key,label in [('test_classifier','Top-three classifier'),('test_ranker','Ranker'),('test_recent_form','Recent form'),('test_market_favourite','Market favourite')]:
            m=report.get(key)
            if not m: continue
            def pct(k): return f'{m[k]:.1%}' if k in m else '—'
            self.metric_tree.insert('','end',values=(label,m.get('races','—'),pct('winner_accuracy'),pct('top_pick_top3'),pct('precision_at_3'),f"{m.get('ndcg_at_3',0):.3f}",f"{m['brier']:.4f}" if 'brier' in m else '—'))
        self.metric_note.set(f"Test: {report.get('test_start')} to {report.get('test_end')} | Selected window: {report.get('selected_years') or 'all'} years")

    def copy_card(self):
        self.pred_date.set(self.card_date.get()); self.pred_course.set(self.card_course.get()); self.refresh_diagnostics()

    def run_prediction(self):
        d=self.pred_date.get().strip(); c=self.pred_course.get()
        try:
            if date.fromisoformat(d).isoformat()!=d: raise ValueError()
        except ValueError: return messagebox.showerror('Invalid date','Enter YYYY-MM-DD.')
        if not (BASE/'outputs/v5/manifest.json').is_file(): return messagebox.showerror('Model missing','Train V5 first.')
        args=['--date',d]
        if c!='ALL': args+=['--course',c]
        if self.write_db.get(): args+=['--write-db']
        self.model_job('future_race_prediction_v5.py',args)

    def open_outputs(self):
        path=BASE/'outputs/v5'; path.mkdir(parents=True,exist_ok=True)
        try:
            if sys.platform=='win32': os.startfile(path)
            else: subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(path)])
        except OSError as e: messagebox.showerror('Open folder',str(e))

    def poll(self):
        try:
            for _ in range(100):
                kind,value=self.events.get_nowait()
                if kind=='log':
                    self.append_log(value)
                elif kind=='rows':
                    self.rows=value
                    self.tree.delete(*self.tree.get_children())
                    for rid,d,n,races in value:
                        self.tree.insert('','end',values=(rid,str(d)[:10],races,n,'Results present' if n else 'Missing'),tags=('present' if n else 'missing',))
                    self.tree.tag_configure('missing',foreground='#a3540c')
                    self.summary.set(f'{len(value):,} registered dates  |  {sum(r[2]==0 for r in value):,} missing  |  {sum(r[2] for r in value):,} horse rows')
                elif kind=='calendar_info':
                    self.calendar_info.set(value)
                elif kind=='calendar_fill':
                    d,c,count=value
                    self.card_date.set(d); self.card_course.set(c); self.card_races.set(f'1-{count}')
                    self.calendar_info.set(f'Official PDF checked: {d} {c}, {count} races. Review before scraping.')
                elif kind=='diagnostics':
                    self.auto_export_diagnostics(value)
                    self.refresh_diagnostics()
                elif kind=='confidence':
                    self.refresh_confidence()
                elif kind=='live':
                    self.refresh_live()
                elif kind=='metrics':
                    self.refresh_metrics()
                elif kind=='done':
                    self.update_elapsed()
                    if value and self.job_label in ('Download local fixtures','Check local race card'):
                        self.calendar_info.set('Check failed; existing fields unchanged. Review log or use manual input.')
                    self.busy=False
                    self.progress.stop()
                    self.progress.configure(value=0)
                    self.status.set(f'{self.job_label} — ' + ('failed; see log' if value else 'finished; review log'))
                    for b in self.buttons: b.configure(state='normal')
        except queue.Empty: pass
        if self.busy: self.update_elapsed()
        self.root.after(100,self.poll)

    def update_elapsed(self):
        if self.started_at is not None:
            seconds=int(time.monotonic()-self.started_at)
            hours,rem=divmod(seconds,3600)
            minutes,seconds=divmod(rem,60)
            self.elapsed.set(f"Elapsed: {hours:02d}:{minutes:02d}:{seconds:02d}")

    def close(self):
        if self.busy: messagebox.showinfo('Task running','Allow the current batch to finish before closing.'); return
        self.save_log_size()
        self.root.destroy()

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
