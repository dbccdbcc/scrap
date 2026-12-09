import csv
import json
import tempfile
import unittest
from pathlib import Path
from patreon_chatgpt_report import export_report

class TestReport(unittest.TestCase):
    def fixture(self,root,name,last='2026-12-06',gate='PASS'):
        p=root/name;p.mkdir()
        (p/'analytics_summary.json').write_text(json.dumps(dict(first_date='2026-09-01',last_date=last,eligible_races=200,starter_rows=2400,supported_groups=1,top3_finishes=600,analytics_version='1.1',audit_version='1.1',structural_gate=gate)),encoding='utf-8')
        (p/'aggregate_statistics.csv').write_text('analysis,group,starts,races,top3,rate_pct,ci_low_pct,ci_high_pct,market_expected_rate_pct,market_difference_pp\nmarket,market_group=1,200,200,120,60,53,67,NaN,\n',encoding='utf-8')
        return p
    def test_reexport_and_null(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.fixture(Path(d),'current'); a=export_report(p);self.assertEqual(a,export_report(p))
            r=json.loads(a.read_text());self.assertIsNone(r['aggregate_statistics'][0]['market_expected_rate_pct']);self.assertEqual(r['previous_window']['status'],'no earlier compatible completed window found')
    def test_previous_earlier_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,'old','2026-12-02');self.fixture(root,'duplicate');p=self.fixture(root,'current');self.fixture(root,'failed','2026-12-05','FAIL');self.fixture(root,'future','2026-12-09')
            r=json.loads(export_report(p).read_text());self.assertEqual(r['previous_window']['summary']['last_date'],'2026-12-02')
    def test_failed_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.fixture(Path(d),'failed',gate='FAIL')
            with self.assertRaises(ValueError):export_report(p)
            self.assertFalse(list(p.glob('RaceLensHK*.json')))
    def test_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.fixture(Path(d),'current');f=p/'aggregate_statistics.csv';f.write_text(f.read_text().replace(',120,60,',',120,61,'))
            with self.assertRaises(ValueError):export_report(p)
if __name__=='__main__':unittest.main()
