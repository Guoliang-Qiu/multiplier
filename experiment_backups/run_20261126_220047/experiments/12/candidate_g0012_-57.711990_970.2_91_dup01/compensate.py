"""Secondary compensated search, sharing the original persisted deadline and cap."""
import json
import time
import search

root=search.ROOT
manifest=json.loads((root/'manifest.json').read_text())
completed=sum('small' in r for r in manifest['trials'])
remaining=max(0,80-completed)
assert remaining <= 32
# Evaluate signed compensation at neighboring output-rounding boundaries;
# every observation is a retained, original semantic pre-compression node.
options=[]
for deletion in ((4,1),(4,2),(5,3),(5,4),(5,5),(5,7),(6,4),(6,5),(6,6),(6,7)):
    col,pos=deletion
    for correction in ((col,('one',)),(col-1,('one',)),(col,('slot',4,1)),
                       (col,('slot',4,2)),(col,('not',4,1)),
                       (col,('and',4,1,4,2)),(col,('or',4,1,4,2)),
                       (col+1,('slot',4,1))):
        if correction[0]>=4 and correction != (col,('slot',col,pos)):
            options.append(((deletion,), (correction,), 'conditional-mean-boundary'))
# Prioritize compact lower columns with one compensation bit; alternatives explore shared predicates.
options.sort(key=lambda t:(t[0][0][0],t[0][0][1], t[1][0][1][0] not in ('one','slot'), t[1][0][1][0]))
options=options[:remaining]
for ds,cs,family in options:
    if search.time_left()<90:break
    i=len(manifest['trials'])
    try:rec=search.trial(ds,cs,family,i)
    except Exception as exc:rec={'index':i,'deletions':ds,'compensation':cs,'error':repr(exc)}
    manifest['trials'].append(rec)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(i,ds,cs,rec.get('cost'),rec.get('small',{}).get('evm_db'),rec.get('large',{}).get('evm_db'),round(search.time_left()),flush=True)
