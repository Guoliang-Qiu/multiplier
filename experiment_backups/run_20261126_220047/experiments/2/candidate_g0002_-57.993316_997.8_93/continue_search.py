"""Continue the same 30-minute deterministic trial budget with diverse singleton slots."""
from pathlib import Path
import json
path=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0002/search.py')
code=path.read_text().split('ranked=sorted(slots,key=')[0]
exec(compile(code,str(path),'exec'))
previous=json.loads((here/'search_manifest.json').read_text())
start=previous['start_monotonic']
deadline=start+1800
manifest=previous
seen={tuple(tuple(s) for s in item['original_deletions']) for item in manifest['trials']}
best=json.loads((here/'best_completed.json').read_text()) if (here/'best_completed.json').exists() else None
for slot in sorted(slots,key=lambda s:(s[0],proxy((s,)),s)):
    if time.monotonic()>=deadline or len(seen)>=80: break
    attempt((slot,))
manifest['elapsed_seconds']=time.monotonic()-start
manifest['best_trial']=best['index'] if best else None
(here/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('DONE',len(seen),'elapsed',manifest['elapsed_seconds'],'best',manifest['best_trial'],flush=True)
