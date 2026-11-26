"""Measured greedy wide mutations, evaluated on fixed stimulus subsets."""
import importlib.util,json,sys,time
from pathlib import Path
import numpy as np
from search import ROOT,deadline,within_budget
sys.path.insert(0,'/home/guoliang/open_question_solver')
base=ROOT/'parent.py'; text=base.read_text()
start=text.index('    def _product_columns(self, a, b, c, d, zero, one):')
stage=text[start:text.index('\ndef build_circuit():')]
prefix=text[:start]+stage.replace('    def _product_columns(self, a, b, c, d, zero, one):','    def _parent_product_layout(self, a, b, c, d, zero, one):',1)
end='\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
def load(p):
    s=importlib.util.spec_from_file_location('cand_'+str(time.monotonic_ns()),p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
orig=load(base).Candidate();a,b,c,d,z,o=orig.setup();cols=orig._product_columns(a,b,c,d,z,o)
slots=[(c,p) for c in range(4,11) for p,node in enumerate(cols[c]) if node!=o]
samples=np.load('/home/guoliang/multiplier/stimulus.npy',mmap_mode='r')
small=np.asarray(samples[::503],dtype=np.int64);large=np.asarray(samples[::83],dtype=np.int64)
def metrics(circ,inputs):
    raw=np.asarray(circ.simulate_many(inputs.tolist()),dtype=np.int64)
    ref=(inputs[:,0]*inputs[:,1]+inputs[:,2]*inputs[:,3]).astype(np.float64)/128
    err=ref-np.floor(raw/128+.5)
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref)))

def create(ds,comp=()):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Remove parent weighted slots and insert local compensation prior to compression."""',
           '        columns = self._parent_product_layout(a, b, c, d, zero, one)']
    for i,(p,col) in enumerate(comp):
        if p is not None:lines.append(f'        observation_{i} = columns[{p[0]}][{p[1]}]')
    for col in sorted(set(c for c,p in ds)):
        for p in sorted((p for c,p in ds if c==col),reverse=True):lines.append(f'        del columns[{col}][{p}]')
    for i,(p,col) in enumerate(comp):lines.append(f'        columns[{col}].append('+('one' if p is None else f'observation_{i}')+')')
    lines.append('        return columns')
    return prefix+'\n'.join(lines)+'\n'+end

manifest={'seed':140004,'deadline':deadline,'parent':{'gate_cost':986.2,'evm_db':-57.90019115841574,'partial_product_count':92},'trials':[]}
previous=json.loads((ROOT/'manifest.json').read_text());seen={tuple(tuple(p) for p in entry['deletions']) for entry in previous['trials'] if 'deletions' in entry}
N=previous['trial_count'];rng=np.random.default_rng(140004)
def test(ds,comp=()):
    global N
    ds=tuple(sorted(set(ds)));key=(ds,tuple(comp))
    if not ds or key in seen or N>=80 or not within_budget(75):return None
    seen.add(key);folder=ROOT/'measured'/f'{N:03d}';folder.mkdir(parents=True,exist_ok=True)
    p=folder/'candidate.py';p.write_text(create(ds,comp))
    try:
        circ=load(p).build_circuit();circ.validate()
        cost=circ.gatecost().total
        evm=metrics(circ,small)
        entry={'path':str(p),'deletions':ds,'compensation':comp,'cost':cost,'slots':circ.partial_product_count,'screen_evm_db':evm}
        if evm<-57.15 and within_budget(70):entry['validation_evm_db']=metrics(circ,large)
        manifest['trials'].append(entry);N+=1
        (ROOT/'measured_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(N,ds,comp,cost,circ.partial_product_count,round(evm,4),round(entry.get('validation_evm_db',0),4),flush=True)
        return entry
    except Exception as ex:
        manifest['trials'].append({'path':str(p),'deletions':ds,'error':repr(ex)});N+=1
        return None

# Probe each individual original slot, followed by measured greedy insertion and removal.
singles=[]
for slot in slots:
    if not within_budget(100):break
    result=test([slot])
    if result:singles.append(result)
valid=sorted((x for x in singles if x.get('validation_evm_db',0)<-57.45),key=lambda x:(x['cost'],x['validation_evm_db']))
for seed in valid[:5]:
    active=list(seed['deletions'])
    for round in range(10):
        if not within_budget(110) or N>=80:break
        target=[x for x in singles if x['deletions'][0] not in active and x['deletions'][0][0]<=8]
        target.sort(key=lambda x:(x['cost'],x['screen_evm_db']))
        options=target[:7]+[target[int(i)] for i in rng.choice(len(target),size=min(4,len(target)),replace=False)] if target else []
        successors=[]
        for t in options:
            if not within_budget(100) or N>=80:break
            r=test(active+[t['deletions'][0]])
            if r and r.get('validation_evm_db',0)<-57.6:successors.append(r)
        if not successors:break
        best=min(successors,key=lambda e:(e['cost']+.7*e['slots'],e['validation_evm_db']))
        active=list(best['deletions'])
manifest['end']=time.monotonic();manifest['total_trials']=N
(ROOT/'measured_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
