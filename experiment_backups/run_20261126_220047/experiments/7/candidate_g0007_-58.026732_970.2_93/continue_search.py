"""Continue original deadline with uncompensated and paired sparse deletions."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import search as s
mfile=s.EXP/'manifest.json'
m=json.loads(mfile.read_text())
seen={tuple(map(tuple,x['deletions'])) for x in m['trials']}
best=m.get('shortlist')
# Favor deletions nearest the quantizer's low-bit boundary, but also deliberately
# sample widely separated columns, constants excluded from original slots.
ordered=sorted(s.all_slots,key=lambda x:(x[0],s.proxy((x,))[0],x[1]))
sets=[(slot,) for slot in ordered]
for col in range(4,11):
    bucket=[p for c,p in s.all_slots if c==col]
    for i in range(len(bucket)-1):
        sets.append(((col,bucket[i]),(col,bucket[i+1])))
for ds in sets:
    if s.time_left()<95 or len(m['trials'])>=80:break
    ds=tuple(sorted(ds))
    if ds in seen:continue
    seen.add(ds)
    r=s.evaluate_trial(ds,(),len(m['trials']),'uncompensated-single-or-adjacent')
    m['trials'].append(r)
    if 'validation_evm' in r and r['validation_evm'] < -57.6 and r['gate_cost'] < 970.2:
        if best is None or (r['gate_cost'],r['validation_evm'],r['partial_product_count']) < (best['gate_cost'],best['validation_evm'],best['partial_product_count']):best=r
    m['shortlist']=best
    mfile.write_text(json.dumps(m,indent=2)+'\n')
m['search_end_monotonic']=__import__('time').monotonic()
if best:
    path=s.EXP/'trials'/f"{best['index']:03d}"/'candidate.py'
    metrics=s.complete(path)
    m['finalist']={'path':str(path),**metrics,'eligible':s.eligible(metrics['objectives'])}
mfile.write_text(json.dumps(m,indent=2)+'\n')
print(json.dumps({'trial_count':len(m['trials']),'best':m.get('finalist'),'remaining_seconds':s.time_left()}))
