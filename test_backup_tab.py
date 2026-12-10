"""Tk smoke test using fake App; no real database or Windows folder opener."""
import tkinter as tk
from tkinter import ttk
from unittest.mock import patch
import unittest
import tempfile
from pathlib import Path
import database_backup_gui as b

class FakeApp:
    def __init__(self): self.busy=False; self.buttons=[]; self.jobs=[]; self.logs=[]
    def button(self,parent,label,cmd):
        button=ttk.Button(parent,text=label,command=cmd);button.pack(side='left');self.buttons.append(button)
    def emit(self,msg): self.logs.append(msg)
    def launch(self,fn,refresh_dates=True,label='Task'):
        self.jobs.append((refresh_dates,label));fn()

class TabTest(unittest.TestCase):
    def test_buttons_and_busy_guard(self):
        root=tk.Tk()
        try:
            root.geometry('760x600')
            tabs=ttk.Notebook(root);tabs.pack(fill='both',expand=True)
            app=FakeApp();b.add_backup_tab(app,tabs);root.update()
            self.assertEqual(tabs.tab(0,'text'),'Database Backup')
            self.assertTrue(all(x.winfo_viewable() for x in app.buttons))
            with tempfile.TemporaryDirectory() as temp, patch.object(b,'BACKUP_ROOT',Path(temp)), patch.object(b,'create_backup') as create, patch.object(b,'verify_backup') as verify, patch.object(b,'latest_backup',return_value=Path(temp)/'example.sql'), patch.object(b.os,'startfile',create=True) as opener:
                for button in app.buttons: button.invoke()
                create.assert_called_once_with(app.emit);verify.assert_called_once();opener.assert_called_once_with(temp)
                self.assertEqual(app.jobs,[(False,'Database backup'),(False,'Verify SQL backup')])
                app.busy=True
                for button in app.buttons: button.invoke()
                self.assertEqual(create.call_count,1);self.assertEqual(verify.call_count,1);self.assertEqual(opener.call_count,1)
        finally: root.destroy()

if __name__=='__main__': unittest.main()
