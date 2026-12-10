import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import database_backup_gui as b
from install_database_backup import patch_source

FIXTURE = '''class App:
    def __init__(self, root):
        tabs = root
        self.build_patreon_tab(tabs)
        self.done = True
    def build_patreon_tab(self,tabs): pass
    def open_patreon_folder(self,kind): pass
    def launch(self,fn,refresh_dates=True,label="Task"): pass
    def button(self,parent,label,cmd): pass
    def emit(self,msg): pass
'''
DUMP = b'-- MySQL dump\nCREATE TABLE example (id INT);\n-- Dump completed on 2026-12-10 09:11:38\n'
CFG = {'DB_HOST':'localhost','DB_USER':'daniel','DB_PASSWORD':'test # pass\\"','DB_NAME':'hkjc'}

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.exe = self.root/'mysqldump.exe'
        self.exe.touch()
        self.logs = []
    def tearDown(self): self.temp.cleanup()
    def fake(self, args, **kwargs):
        self.assertNotIn(CFG['DB_PASSWORD'], ' '.join(args))
        cnf = Path(args[1].split('=',1)[1])
        self.cnf = cnf
        self.assertIn('password=', cnf.read_text())
        self.assertIn('--single-transaction',args)
        self.assertEqual(args[-1],'hkjc')
        target = next(x.split('=',1)[1] for x in args if x.startswith('--result-file='))
        Path(target).write_bytes(DUMP)
        return subprocess.CompletedProcess(args,0,b'',b'')
    def test_success_and_new_versions(self):
        with patch.object(b.subprocess,'run',side_effect=self.fake):
            first=b.create_backup(self.logs.append,self.root,self.exe,CFG)
            second=b.create_backup(self.logs.append,self.root,self.exe,CFG)
        self.assertNotEqual(first,second)
        self.assertTrue(first.exists())
        self.assertFalse(self.cnf.exists())
        self.assertEqual(b.latest_backup(self.root),second)
        b.verify_backup(first,self.logs.append)
        self.assertFalse(any(CFG['DB_PASSWORD'] in x for x in self.logs))
    def test_corruption_and_missing_sidecar(self):
        with patch.object(b.subprocess,'run',side_effect=self.fake):
            file=b.create_backup(self.logs.append,self.root,self.exe,CFG)
        file.write_bytes(DUMP.replace(b'id INT',b'id BIGINT'))
        with self.assertRaisesRegex(RuntimeError,'SHA-256 mismatch'): b.verify_backup(file,self.logs.append)
        file.with_name(file.name+'.sha256.csv').unlink()
        with self.assertRaisesRegex(RuntimeError,'sidecar missing'): b.verify_backup(file,self.logs.append)
    def test_failed_dump_not_published(self):
        with patch.object(b.subprocess,'run',return_value=subprocess.CompletedProcess([],2,b'',b'error')):
            with self.assertRaisesRegex(RuntimeError,'exit code 2'): b.create_backup(self.logs.append,self.root,self.exe,CFG)
        self.assertEqual(list(self.root.glob('*.sql')),[])
    def test_missing_completion_marker(self):
        def partial(args,**kwargs):
            self.fake(args,**kwargs)
            target=next(x.split('=',1)[1] for x in args if x.startswith('--result-file='))
            Path(target).write_bytes(b'incomplete')
            return subprocess.CompletedProcess(args,0,b'',b'')
        with patch.object(b.subprocess,'run',side_effect=partial):
            with self.assertRaisesRegex(RuntimeError,'completion marker'): b.create_backup(self.logs.append,self.root,self.exe,CFG)
        self.assertEqual(list(self.root.glob('*.sql')),[])
    def test_warning_fails_closed(self):
        def warning(args,**kwargs):
            self.fake(args,**kwargs)
            return subprocess.CompletedProcess(args,0,b'',b'warning')
        with patch.object(b.subprocess,'run',side_effect=warning):
            with self.assertRaisesRegex(RuntimeError,'warning/error'): b.create_backup(self.logs.append,self.root,self.exe,CFG)
        self.assertEqual(list(self.root.glob('*.sql')),[])
    def test_patch_guards(self):
        out=patch_source(FIXTURE)
        self.assertEqual(out.replace('        from database_backup_gui import add_backup_tab\n        add_backup_tab(self, tabs)\n',''),FIXTURE)
        with self.assertRaisesRegex(ValueError,'already present'): patch_source(out)
        with self.assertRaisesRegex(ValueError,'methods missing'): patch_source(FIXTURE.replace('open_patreon_folder','other'))
        with self.assertRaisesRegex(ValueError,'anchor missing'): patch_source(FIXTURE.replace('self.build_patreon_tab(tabs)','self.build_patreon_tab(root)'))
        out2=patch_source(FIXTURE.replace('\n','\r\n'))
        self.assertNotIn('\n',out2.replace('\r\n',''))
    def test_option_escape(self):
        self.assertEqual(b.option_value('a\\"#;'),'"a\\\\\\"#;"')
        with self.assertRaises(ValueError): b.option_value('a\nb')

if __name__=='__main__': unittest.main()
