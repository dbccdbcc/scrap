"""Read-only audit of existing MySQL tables. No schema or data modifications."""
import argparse
import pandas as pd
from feature_engine_v5 import KEY,prepare,seconds,finish,horse_code,horse_name
from model_common_v5 import database,history

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv'); a=p.parse_args()
    engine=None if a.csv else database(); raw=pd.read_csv(a.csv) if a.csv else history(engine)
    print('Raw records:',len(raw)); print('Finish position codes:\n',raw.loc[raw.pla.map(finish).isna(),'pla'].value_counts(dropna=False).to_string())
    print('Parsed finishing times:',raw.finish_time.map(seconds).notna().sum())
    clean=prepare(raw,True); print('Clean race count:',clean.groupby(KEY).ngroups)
    for col in ['distance','race_class','surface','track','going']:
        print(col,'missing:',int((clean[col].isna()|clean[col].astype(str).str.strip().isin(['','N/A','UNK'])).sum()))
    print('Horses with codes:',int(clean.horse_code.ne('').sum()))
    names=clean[clean.horse_code.ne('')].groupby('horse_name').horse_code.nunique(); print('Names with multiple codes:',int(names.gt(1).sum()))
    codes=clean[clean.horse_code.ne('')].groupby('horse_code').horse_name.nunique(); print('Codes with multiple names:',int(codes.gt(1).sum()))
    if engine is not None:
        missing=pd.read_sql('SELECT rd.id,rd.RaceDate FROM racedates rd WHERE rd.RaceDate <= (SELECT MAX(race_date) FROM race_results) AND NOT EXISTS (SELECT 1 FROM race_results rr WHERE rr.raceDateId=rd.id) ORDER BY rd.RaceDate',engine)
        print('Master dates without any results:',len(missing)); print(missing.to_string(index=False))
        dup=pd.read_sql('SELECT race_date,course,race_no,horse_no,COUNT(*) AS n FROM future_races GROUP BY race_date,course,race_no,horse_no HAVING COUNT(*)>1',engine)
        print('Duplicate future card groups:',len(dup))
if __name__=='__main__': main()
