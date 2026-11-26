"""Second deterministic stage: sparse, wide, and backward deletion restarts.
Uses the fixed-workload ranking and trial evaluator from search.py without replaying stage 1.
"""
import json
import time
from pathlib import Path
p=Path(__file__).with_name('search.py')
src=p.read_text().split('# Proxy greedy expansion + beam diversity, seeded hill climbing with backwards deletion.')[0]
exec(compile(src,str(p),'exec'))
old=json.loads((HERE/'manifest.json').read_text())
manifest=old
manifest['stage2_start_monotonic']=start
# The original 30-minute clock is retained; stage 2 is not another search budget.
deadline=old['deadline_monotonic']
seen={frozenset(tuple(pair) for pair in rec['deletions']) for rec in old['trials']}
# The initial proxy misses nonlinear carry and majority behavior: score deletion alone
# by complete sample simulation rather than assuming arithmetic bit contribution.
def consider(parts,actions=()):
    if time.monotonic()>deadline-70 or len(manifest['trials'])>=80:return
    s=frozenset(parts)
    if not s or len(s)>24 or len(actions)>8 or s in seen:return
    seen.add(s)
    score=proxy(s,actions)
    screen(s,list(actions),score)

# Rank all deletions using precompression expected weighted contribution; favor
# truncations, sparse top positions and low-boundary zero-aware compensations.
ranked=sorted(locations,key=lambda p:(p[0],-abs(float(vals[slot_to_node[p]].mean())-.5),p[1]))
for pair in ranked:
    if time.monotonic()>deadline-70 or len(manifest['trials'])>=65:break
    consider([pair])

# Broad contiguous groups, sparse spaced patterns and random restarts, up to 24.
import random
r=random.Random(44225)
patterns=[]
for size in (3,5,8,12,16,20,24):
    for low in (4,5,6,7,8):
        ordered=[x for x in ranked if low<=x[0]<=min(10,low+3)]
        patterns.append(frozenset(ordered[:size]))
    for _ in range(7):
        patterns.append(frozenset(r.sample(locations,min(size,len(locations)))))
# Backward deletion from large sets selected by mean/error-biased ranking.
for size in (24,20,16,12,8,5):
    base=ranked[:size]
    patterns.append(frozenset(base))
    patterns.extend(frozenset(base[:i]+base[i+1:]) for i in range(min(4,len(base))))
for s in patterns:
    if time.monotonic()>deadline-70 or len(manifest['trials'])>=80:break
    acts,score=tune(s)
    consider(s,acts)
manifest['stage2_end_monotonic']=time.monotonic()
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('STAGE2_ENDED',len(manifest['trials']),'elapsed',time.monotonic()-start,flush=True)
