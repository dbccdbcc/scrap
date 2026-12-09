"""Display the saved out-of-sample evaluation from train_model_v5.py."""
import json
from model_common_v5 import OUT
if __name__=='__main__':
    path=OUT/'backtest.json'
    if not path.exists(): raise SystemExit('Run train_model_v5.py first; it performs the walk-forward backtest.')
    print(json.dumps(json.loads(path.read_text()),indent=2))
