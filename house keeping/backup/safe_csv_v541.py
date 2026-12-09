"""Atomic CSV exports; fall back to unique files if Windows locks target."""
from pathlib import Path
from datetime import datetime,timezone
import os,uuid

def export_csv(frame,path):
    path=Path(path); tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        frame.to_csv(tmp,index=False,encoding='utf-8-sig')
        try: os.replace(tmp,path)
        except PermissionError:
            alt=path.with_name(path.stem+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]+path.suffix)
            os.replace(tmp,alt); print(f'Warning: {path.name} locked; exported to {alt.name}',flush=True); return alt
        return path
    finally:
        if tmp.exists(): tmp.unlink()
