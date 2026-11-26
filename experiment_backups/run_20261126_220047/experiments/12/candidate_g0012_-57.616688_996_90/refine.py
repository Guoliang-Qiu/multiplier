"""Complement original wide exploration with sparse weighted deletions and local compensation."""
import json
import time
import numpy as np
import search as S

if __name__ == '__main__':
    original = S.load(S.HERE/'parent.py').Candidate()
    a,b,c,d,z,o = original.setup()
    cols = original._product_columns(a,b,c,d,z,o)
    samples = S.STIMULUS[::256].copy()
    vals = S.node_values(original,samples)
    slots = [(col,pos,node) for col in range(4,11) for pos,node in enumerate(cols[col])
             if original.nodes[node].kind not in ('ZERO','ONE')]
    # Isolated large-column deletion weighs squared residual, source cone, and
    # rounding-boundary crossing; repeated-node uses remain distinct slots.
    contributions = [(float(np.mean(vals[node]))*(1<<col),float(np.mean(vals[node])),col,pos,node)
                     for col,pos,node in slots]
    (S.HERE/'slot_statistics.json').write_text(json.dumps(contributions,indent=2)+'\n')
    order = sorted(slots,key=lambda s:(s[0],abs(float(np.mean(vals[s[2]]))-.5),s[1]))
    # First cover columns 7-10 and then low-column positions, rather than
    # concentrating all deletions in column 4 as a basic arithmetic proxy does.
    order = [x for x in order if x[0]>=7]+[x for x in order if x[0]<7]
    survivors=[]
    for col,pos,node in order:
        if time.monotonic()+65>=S.DEADLINE or len(S.RECORDS)>=70: break
        choices = [([],), ([(col,'ONE',())],)] if col<7 else [([],)]
        for (comp,) in choices:
            if time.monotonic()+65>=S.DEADLINE or len(S.RECORDS)>=70: break
            rec=S.trial([(col,pos)],comp)
            if rec and rec.get('validation') and rec['gate_cost']<995:
                survivors.append(rec)
    survivors.sort(key=lambda x:(x['validation'][0]+.005*(x['gate_cost']-996),x['index']))
    print('SURVIVORS',[(r['index'],r['deletions'],r['gate_cost'],r['validation'][0]) for r in survivors[:12]],flush=True)
    for i,r in enumerate(survivors[:6]):
        for t in survivors[i+1:12]:
            if len(S.RECORDS)>=80 or time.monotonic()+65>=S.DEADLINE:break
            if r['deletions'][0]==t['deletions'][0]:continue
            dels=sorted(r['deletions']+t['deletions'])
            comp=list(r['compensation'])+list(t['compensation'])
            S.trial(dels,comp)
    print('FINISH',len(S.RECORDS),S.DEADLINE-time.monotonic(),flush=True)
