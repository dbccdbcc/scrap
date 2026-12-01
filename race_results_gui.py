import os
import time
import sys
import queue
import threading
import subprocess
from pathlib import Path
from datetime import date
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


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.busy = False
        self.rows = []
        root.title('HKJC | Horse Racing Manager V5.4 — Live tracking')
        root.geometry('1000x730')
        root.minsize(760, 560)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TButton', padding=7)
        style.configure('Treeview', rowheight=25)
        frame = ttk.Frame(root, padding=18)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='Horse Racing Manager V5.4', font=('Segoe UI', 22, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='Historical results • Race cards • Model training • Predictions').pack(anchor='w', pady=(2,16))
        self.status = tk.StringVar(value='Ready')
        self.elapsed = tk.StringVar(value='Elapsed: 00:00:00')
        self.started_at = None
        self.job_label = ''
        status_frame = ttk.Frame(frame)
        status_frame.pack(fill='x', pady=(0,3))
        ttk.Label(status_frame,textvariable=self.status).pack(side='left')
        ttk.Label(status_frame,textvariable=self.elapsed).pack(side='right')
        self.progress = ttk.Progressbar(frame, mode='indeterminate', maximum=100)
        self.progress.pack(fill='x', pady=(0,12))
        tabs = ttk.Notebook(frame)
        tabs.pack(fill='both', expand=True)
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
        ttk.Label(card, text='Writes to future_races. Historical results and master dates are not changed.').pack(anchor='w')
        self.build_model_tabs(tabs)
        self.build_live_tab(tabs)
        log_header = ttk.Frame(frame)
        log_header.pack(fill='x', pady=(12,4))
        ttk.Label(log_header,text='Activity log',font=('Segoe UI',11,'bold')).pack(side='left')
        ttk.Button(log_header,text='Clear log',command=self.clear_log).pack(side='right')
        log_frame = ttk.Frame(frame)
        log_frame.pack(fill='both',expand=True)
        self.log = tk.Text(log_frame,height=9,wrap='word',bg='#182332',fg='#e5edf5',font=('Consolas',10),state='disabled')
        sb2=ttk.Scrollbar(log_frame,command=self.log.yview)
        self.log.configure(yscrollcommand=sb2.set)
        self.log.pack(side='left',fill='both',expand=True)
        sb2.pack(side='right',fill='y')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100,self.poll)
        self.refresh()

    def clear_log(self):
        # Runs on the Tk main thread; incoming worker messages continue normally.
        self.log.configure(state='normal')
        try:
            self.log.delete('1.0', 'end')
        finally:
            self.log.configure(state='disabled')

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
        self.metric_tree=ttk.Treeview(back,columns=('model','races','winner','place','precision','ndcg','brier'),show='headings',height=5)
        for key,label,width in [('model','Model',170),('races','Races',65),('winner','Winner',75),('place','Top pick places',105),('precision','Precision@3',95),('ndcg','NDCG@3',85),('brier','Brier',75)]:
            self.metric_tree.heading(key,text=label); self.metric_tree.column(key,width=width,anchor='center')
        self.metric_tree.pack(fill='both',expand=True); self.metric_note=tk.StringVar(value='Train the model first, then refresh metrics.'); ttk.Label(back,textvariable=self.metric_note).pack(anchor='w')
        ttk.Label(pred,text='Predict selected race meeting',font=('Segoe UI',16,'bold')).pack(anchor='w')
        self.pred_date=tk.StringVar(); self.pred_course=tk.StringVar(value='HV'); self.write_db=tk.BooleanVar(value=True)
        f=ttk.Frame(pred); f.pack(anchor='w',pady=8)
        ttk.Label(f,text='Race date (YYYY-MM-DD)').grid(row=0,column=0,sticky='w',padx=8,pady=5); ttk.Entry(f,textvariable=self.pred_date,width=22).grid(row=0,column=1)
        ttk.Label(f,text='Course').grid(row=1,column=0,sticky='w',padx=8,pady=5); ttk.Combobox(f,textvariable=self.pred_course,values=('ST','HV','ALL'),state='readonly',width=19).grid(row=1,column=1)
        ttk.Checkbutton(pred,text='Write to future_predictions_v5 (V4 remains untouched)',variable=self.write_db).pack(anchor='w')
        b=ttk.Frame(pred); b.pack(anchor='w',pady=10); self.button(b,'Use race card selection',self.copy_card); self.button(b,'Run prediction',self.run_prediction); self.button(b,'Open output folder',self.open_outputs)
        ttk.Label(pred,text='CSV + TreeSHAP explanations saved. Historical cache is automatic.').pack(anchor='w')

    def build_live_tab(self,tabs):
        live=ttk.Frame(tabs,padding=12); tabs.add(live,text='Prediction History')
        ttk.Label(live,text='Live prediction history',font=('Segoe UI',16,'bold')).pack(anchor='w')
        ttk.Label(live,text='Official metrics use the latest snapshot before the Hong Kong meeting date.').pack(anchor='w')
        b=ttk.Frame(live); b.pack(anchor='w',pady=6)
        self.button(b,'Evaluate completed races',lambda:self.model_job('prediction_history_v54.py',[]))
        self.button(b,'Refresh saved report',self.refresh_live)
        self.button(b,'Open history reports',self.open_live)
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

    def refresh_live(self):
        import csv
        path=BASE/'outputs/live_history/race_evaluation.csv'
        if not path.exists(): return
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
            with subprocess.Popen([sys.executable,'-u',str(path),*args],cwd=BASE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
                for line in proc.stdout: self.emit(line.rstrip())
                code=proc.wait()
            if code: raise RuntimeError(f'{script} exited with code {code}')
            self.emit(f'Completed: {script}')
            if script in ('train_model_v5.py','backtest_v5.py'): self.events.put(('metrics',None))
            if script=='prediction_history_v54.py': self.events.put(('live',None))
            if script=='future_race_prediction_v5.py' and '--write-db' in args: self.evaluate_live_worker()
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
        self.pred_date.set(self.card_date.get()); self.pred_course.set(self.card_course.get())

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
                    self.log.configure(state='normal'); self.log.insert('end',value+'\n'); self.log.see('end'); self.log.configure(state='disabled')
                elif kind=='rows':
                    self.rows=value
                    self.tree.delete(*self.tree.get_children())
                    for rid,d,n,races in value:
                        self.tree.insert('','end',values=(rid,str(d)[:10],races,n,'Results present' if n else 'Missing'),tags=('present' if n else 'missing',))
                    self.tree.tag_configure('missing',foreground='#a3540c')
                    self.summary.set(f'{len(value):,} registered dates  |  {sum(r[2]==0 for r in value):,} missing  |  {sum(r[2] for r in value):,} horse rows')
                elif kind=='live':
                    self.refresh_live()
                elif kind=='metrics':
                    self.refresh_metrics()
                elif kind=='done':
                    self.update_elapsed()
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
        self.root.destroy()

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
