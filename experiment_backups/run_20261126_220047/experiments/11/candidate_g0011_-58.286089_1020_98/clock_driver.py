import json,time
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0003/clock.json')
if not p.exists():
 start=time.monotonic();p.write_text(json.dumps({'start':start,'deadline':start+1800,'seed':110003,'budget_seconds':1800})+'\n')
