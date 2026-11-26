"""Targeted seeded beam and backward refinement within the original deadline.

Invoked after search.py; counts toward its overall 80 complete configurations.
"""
import json
import itertools
from pathlib import Path
import search as s

manifest = s.HERE / 'manifest.jsonl'
existing = [json.loads(line) for line in manifest.read_text().splitlines()]
seen = {tuple(tuple(key) for key in e['deletions']) for e in existing}
# Backward deletion from wide low-column blocks and beam expansion from the
# individually ranked low-weight slots. Diversity is enforced by subset size.
small_keys = [k for k in s.slot_keys if k[0] <= 6]
all_choices = []
for size in (1,2,3,4,5,6,7,8,10,12):
    keys = small_keys[:16]
    if size <= 3: combos = itertools.combinations(keys,size)
    else:
        combos = (tuple(keys[start:start+size]) for start in range(len(keys)-size+1))
    ranked=[]
    for group in combos:
        if s.time_left() < 120: break
        group=tuple(sorted(group))
        if group in seen:continue
        # Predicted rounded-output loss, bias, variance, and quantization
        # boundary crossing all contribute to this exact-subset proxy.
        actions, mse = s.compensation(group)
        x=s.predicted(group,actions)
        bias=abs(float((s.reference-(s.np.floor(x/128+.5))).mean()))
        score=mse + .00005*bias - .0000003*len(group) + .0000001*len(actions)
        ranked.append((score, group))
    ranked.sort(key=lambda pair:pair[0])
    all_choices += [(score,group,f'beam_{size}') for score,group in ranked[:8]]
all_choices.sort(key=lambda z:z[0])
# Generate no more than 17 further complete circuits, while retaining several
# distinct sizes instead of allowing one small-size class to monopolize trials.
selected=[];counts={}
for score,group,label in all_choices:
    size=len(group)
    if group in seen or counts.get(size,0)>=4:continue
    selected.append((group,label,score));seen.add(group);counts[size]=counts.get(size,0)+1
    if len(selected)>=80-len(existing):break
for group,label,score in selected:
    if s.time_left()<125:break
    s.trial(group,len(existing),label)
    existing.append(json.loads(manifest.read_text().splitlines()[-1]))
(s.HERE/'refinement_summary.json').write_text(json.dumps({'trials':len(existing),'remaining':s.time_left(),
    'selected':[{'deletions':g,'pattern':l,'proxy':p} for g,l,p in selected]},indent=2)+'\n')
