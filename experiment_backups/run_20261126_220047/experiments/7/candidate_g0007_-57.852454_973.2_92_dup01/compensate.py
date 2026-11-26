"""Rank cheap explicit compensation gates before the last complete trial screens."""
import json
import numpy as np
import search as s
s.check_deadline()
manifest=json.loads(s.MANIFEST.read_text())
remaining_trials=80-len(manifest['trials'])
assert remaining_trials>=0
pool=[]
# Greedy stump and shallow shared AND/OR/XOR predicates over direct retained inputs.
base=[]
for bus,name in enumerate('abcd'):
    for bit in range(9):
        base.append((f'{name}[{bit}]',((s.STIM[s.indices,bus]>>bit)&1).astype(np.int64), 0))
for col in (5,6,7,8):
    for pos,node in enumerate(s.original[col]):
        base.append((f'cols[{col}][{pos}]',s.values[node],0))
features=list(base)
for i in range(len(base)):
    s.check_deadline()
    for j in range(i+1,len(base)):
        x,y=base[i],base[j]
        for op,arr in [('and',x[1]&y[1]),('or',x[1]|y[1]),('xor',x[1]^y[1])]:
            if op=='and': expr=f'self._and({x[0]}, {y[0]})'
            elif op=='or':expr=f'self._or({x[0]}, {y[0]})'
            else:expr=f'self._xor({x[0]}, {y[0]})'
            features.append((expr,arr,2 if op=='xor' else 1))
for deletion in [((4,p),) for p in range(5)]+[((5,p),) for p in range(7)]+[((4,4),(5,p)) for p in range(7)]:
    s.check_deadline()
    delta=sum((1<<col)*s.values[s.original[col][pos]] for col,pos in deletion)
    for col in (4,5,6):
        for expr,arr,cost in features:
            s.check_deadline()
            if expr.startswith('cols[') and any(int(expr[5])==dc for dc,_ in deletion):continue
            raw=s.parent_raw-delta+(1<<col)*arr
            residual=s.REF[s.indices]-np.floor(raw/128+.5)
            mse=float(np.mean(residual**2))
            pool.append((mse+.0002*cost,deletion,col,expr,cost,mse))
pool.sort(key=lambda x:x[0])
selected=[]
for item in pool:
    if len(selected)>=remaining_trials:break
    _,deletion,col,expr,cost,mse=item
    key=(deletion,col,expr)
    if key not in {(x[1],x[2],x[3]) for x in selected} and (not selected or (deletion,col)!=(selected[-1][1],selected[-1][2])):
        selected.append(item)
ranked_path=s.HERE/'compensation_ranking.json'
ranked_path.write_text(json.dumps([{'proxy':a,'deletions':b,'column':c,'observation':d,'fanin_cost':e,'proxy_mse':f} for a,b,c,d,e,f in pool[:120]],indent=2)+'\n')
for item in selected:
    s.check_deadline()
    _,deletion,col,expr,complexity,pred=item
    s.trial_number=len(manifest['trials'])
    s.records=manifest['trials']
    s.finalists=manifest['shortlist']
    # Keep original observations semantic: column positions referenced before deletions
    # are valid only when their column has not itself been deleted.
    result=s.try_trial(deletion) if False else None
    s.trial_number+=1
    folder=s.HERE/f'trial_{s.trial_number:03d}'
    folder.mkdir(exist_ok=True)
    path=folder/'candidate.py'
    path.write_text(s.source_for(deletion,[(col,expr)]))
    circuit=s.load(path).build_circuit()
    cost=circuit.gatecost().total
    raw=np.asarray(circuit.simulate_many(s.STIM[s.indices].tolist()),dtype=np.int64)
    screen=s.scores(raw,s.indices)
    record={'deletions':deletion,'compensation':[(col,expr)],'observations':[expr],'cost':cost,'slots':circuit.partial_product_count,'screen':screen,'path':str(path),'seed':70407,'proxy':{'mse':pred,'complexity':complexity},'deadline':s.timing['deadline_monotonic']}
    if screen['evm_db'] < -57.45 and cost < 973.2:
        s.check_deadline()
        rawv=np.asarray(circuit.simulate_many(s.STIM[s.valid_indices].tolist()),dtype=np.int64)
        record['validation']=s.scores(rawv,s.valid_indices)
        if record['validation']['evm_db'] < -57.55:s.finalists.append(record)
    s.records.append(record)
    (folder/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    manifest['trials']=s.records;manifest['shortlist']=s.finalists
    s.MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'remaining_seconds':s.remaining(),'trials':len(s.records),'survivors':s.finalists,'compensated':s.records[-remaining_trials:]},default=str))
