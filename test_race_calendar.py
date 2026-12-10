import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock
import race_calendar as rc

class CalendarTests(unittest.TestCase):
    def test_url(self):
        self.assertEqual(rc.pdf_url('2026-12-13'),rc.ROOT+'20261213_starter_all.pdf')
    def test_bad_pdf(self):
        with self.assertRaises(ValueError): rc.parse_pdf(b'<html>not ready</html>')
    def test_changes(self):
        report={'day':'2026-12-09','course':'HV','fixtures':[('2026-12-13','ST'),('2026-12-29','HV')]}
        old=[('2026-12-02','HV','scheduled'),('2026-12-09','HV','scheduled'),('2026-12-13','HV','scheduled'),('2026-12-29','HV','review')]
        self.assertEqual(rc.changes(old,report),{'added':[('2026-12-13','ST')],'review':[('2026-12-13','HV')],'restored':[('2026-12-29','HV')]})
    def test_old_version(self):
        conn=MagicMock(); cur=conn.cursor.return_value.__enter__.return_value
        cur.fetchone.return_value=('2026-12-13','2026-12-12 11:30:00','other')
        with self.assertRaises(ValueError): rc.save_pdf(lambda:conn,{'day':'2026-12-09','version':'2026-12-08 11:30:00','season':'2026/2027','sha256':'a'})
        conn.rollback.assert_called_once();conn.commit.assert_not_called()
    def test_next_review(self):
        conn=MagicMock();cur=conn.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value=[('2026-12-13','ST','review')]
        with self.assertRaises(ValueError):rc.next_meeting(lambda:conn)
    @unittest.skipUnless(os.getenv('RACELENS_TEST_PDF'),'Set RACELENS_TEST_PDF to original Dec 9 PDF')
    def test_real_pdf(self):
        data=Path(os.environ['RACELENS_TEST_PDF']).read_bytes()
        p=rc.parse_pdf(data,'2026-12-09','HV')
        self.assertEqual((p['count'],len(p['fixtures']),sum(c=='ST' for d,c in p['fixtures'])),(9,61,34))
        self.assertEqual(p['fixtures'][0],('2026-12-13','ST'))
        self.assertEqual(p['fixtures'][-1],('2027-07-14','HV'))
        self.assertIn(('2026-12-29','HV'),p['fixtures'])
        with self.assertRaises(ValueError):rc.parse_pdf(data,'2026-12-13','HV')
        with self.assertRaises(ValueError):rc.parse_pdf(data,'2026-12-09','ST')
    @unittest.skipUnless(os.getenv('RACELENS_TEST_PDF'),'Set RACELENS_TEST_PDF to original Dec 9 PDF')
    def test_save_mock(self):
        p=rc.parse_pdf(Path(os.environ['RACELENS_TEST_PDF']).read_bytes())
        conn=MagicMock();cur=conn.cursor.return_value.__enter__.return_value
        cur.fetchone.return_value=None;cur.fetchall.return_value=[]
        diff=rc.save_pdf(lambda:conn,p)
        self.assertEqual(len(diff['added']),62)
        conn.commit.assert_called_once()
        sql=' '.join(str(c.args[0]) for c in cur.execute.call_args_list)
        self.assertNotIn('race_results ',sql);self.assertNotIn('future_races',sql)

if __name__=='__main__':unittest.main()
