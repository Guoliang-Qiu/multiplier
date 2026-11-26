"""Seeded wide partial-product deletion search using only fixed stimulus.npy."""
import os,sys,time,json,random,subprocess
from pathlib import Path
start=time.monotonic(); deadline=start+30*60
root=Path('/home/guoliang/multiplier'); exp=root/'experiments/4/candidate_g0004_0006'
sys.path[:0]=[str(root),'/home/guoliang/open_question_solver']
import numpy as np
import eval as ev
source=(exp/'parent.py').read_text(); Parent=ev.load_module(exp/'parent.py').Candidate
class Capture(Parent):
    def _product_columns(self,a,b,c,d,zero,one):
        columns=super()._product_columns(a,b,c,d,zero,one)
        self.snapshot=[x[:] for x in columns]
        return columns
parent=Capture();parent._build_circuit(); layout=parent.snapshot
slots=[(c,p,n) for c,b in enumerate(layout[:11]) for p,n in enumerate(b) if n not in (parent._zero,parent._one)]
print('start',start,'deadline',deadline,'layout',[(i,len(b)) for i,b in enumerate(layout)],flush=True)
work=np.load(root/'stimulus.npy',mmap_mode='r');rng=np.random.default_rng(20260406)
order=rng.permutation(len(work)); small=np.asarray(work[order[:2048]],dtype=np.int64);large=np.asarray(work[order[:16384]],dtype=np.int64)
def simulate(circuit,stim,probes=()):
    n=len(stim); v=[None]*len(circuit.nodes)
    for bus in range(4):
        for bit,i in enumerate(circuit.input_ids[bus*9:(bus+1)*9]):v[i]=((stim[:,bus]>>bit)&1).astype(np.uint8)
    zero=np.zeros(n,dtype=np.uint8);one=np.ones(n,dtype=np.uint8)
    for i,node in enumerate(circuit.nodes):
        if v[i] is not None:continue
        kind=node.kind; ins=[v[j] for j in node.inputs]
        if kind=='ZERO':v[i]=zero
        elif kind=='ONE':v[i]=one
        elif kind=='NOT':v[i]=ins[0]^one
        elif kind=='AND':v[i]=ins[0]&ins[1]
        elif kind=='OR':v[i]=ins[0]|ins[1]
        elif kind=='XOR':v[i]=ins[0]^ins[1]
        elif kind=='MUX_XOR':v[i]=ins[4]^((ins[0]&ins[1])|(ins[2]&ins[3]))
        else:raise ValueError(kind)
    out=np.zeros(n,dtype=np.int64)
    for bit,i in enumerate(circuit.output_ids):out+=v[i].astype(np.int64)*(1<<bit)
    return np.where(out&(1<<18),out-(1<<19),out),[v[j] for j in probes]
def measure(raw,stim):
    ref=(stim[:,0]*stim[:,1]+stim[:,2]*stim[:,3]).astype(np.float64)/128
    e=ref-np.floor(raw/128+.5)
    return float(20*np.log10(np.linalg.norm(e)/np.linalg.norm(ref))),float(np.mean(e*e))
raw,signals=simulate(parent,small,sorted(set(n for _,_,n in slots)))
sig=dict(zip(sorted(set(n for _,_,n in slots)),signals))
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)/128
rank=[]
for c,p,n in slots:
    val=sig[n].astype(np.float64)*(1<<c)
    rank.append(((c,p),3*(c<6)+1/(1+np.std(val)/64)-abs(np.mean(val))/300))
rank.sort(key=lambda x:(-x[1],x[0])); positions=[x for x,_ in rank]
print('parent subset',measure(raw,small),'top',rank[:30],flush=True)
features=[]
for bus in 'abcd':
    for bit in range(7):
        x=((small[:, 'abcd'.index(bus)]>>bit)&1).astype(np.uint8)
        features.append((f'{bus}[{bit}]',x,0))
for bus in 'bd':
    for bit in range(4):
        x=((small[:, 'abcd'.index(bus)]>>bit)&1).astype(np.uint8)
        features.append((f'self._not({bus}[{bit}])',1-x,0))
for bus in 'bd':
    for b in range(4):
        for other in 'ac':
            for t in range(3):
                x=((small[:, 'abcd'.index(bus)]>>b)&1).astype(np.uint8)
                y=((small[:, 'abcd'.index(other)]>>t)&1).astype(np.uint8)
                features.append((f'self._and({bus}[{b}], {other}[{t}])',x&y,1))
features.insert(0,('one',np.ones(len(small),dtype=np.uint8),0))
head=source[:source.index('    def _product_columns(self, a, b, c, d, zero, one):')]
body=source[source.index('    def _product_columns(self, a, b, c, d, zero, one):'):source.index('\ndef build_circuit():')].rstrip()
assert body.endswith('return columns')
def generate(deleted,comp):
    extra='\n        # Additional original-slot deletions, descending positions.\n'
    for c in sorted(set(c for c,_ in deleted)):
        for p in sorted((p for col,p in deleted if col==c),reverse=True):extra+=f'        del columns[{c}][{p}]\n'
    for c,expression in comp:extra+=f'        columns[{c}].append({expression})\n'
    return head+body[:-len('return columns')]+extra+'        return columns\n\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
pareto=[(953.2,-57.65402447296011,92),(958.2,-57.77611271366918,93),(960.2,-57.84158629896105,92),(960.2,-57.61668813404249,90),(965.2,-57.65277192275167,91),(970.2,-57.71198998619433,91),(973.2,-57.852453944355204,92),(980.2,-58.026732013627964,94),(986.2,-57.90019115841574,92),(996.8,-57.99331559074916,92),(1010.6,-58.18330682718984,93),(1049,-58.22801352282732,99),(1057,-58.291617784559755,100),(1067.2,-58.34955620145295,101)]
def dominated(t):return any(all(x<=y+1e-8 for x,y in zip(p,t)) and any(x<y-1e-8 for x,y in zip(p,t)) for p in pareto)
manifest={'seed':20260406,'start_monotonic':start,'deadline_monotonic':deadline,'layout':[(i,len(b)) for i,b in enumerate(layout)],'parent':{'cost':996.8,'evm':-57.99331559074916,'slots':92},'trials':[],'finalists':[]}
randomgen=random.Random(20260406);patterns=[]
for size in (1,2,3,4,5,6,8,10,12,16,20,24):
    patterns += [tuple(sorted(positions[:size])),tuple(sorted(positions[size//3:size//3+size]))]
    for col in (3,4,5,6,7):patterns.append(tuple(sorted([x for x in positions if col<=x[0]<=min(col+2,10)][:size])))
    for stride in (2,3):patterns.append(tuple(sorted(positions[::stride][:size])))
    for repeat in range(2):patterns.append(tuple(sorted(randomgen.sample(positions[:min(len(positions),max(15,3*size))],min(size,len(positions))))))
groups={}
for c,p,n in slots:groups.setdefault(n,[]).append((c,p))
patterns += [tuple(sorted(v[:24])) for v in groups.values() if len(v)>1]
seen=set();short=[]
for deletion in patterns:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
    if not deletion or len(deletion)>24 or deletion in seen:continue
    seen.add(deletion)
    removed=sum((sig[layout[c][p]].astype(np.int64)<<c for c,p in deletion),np.zeros(len(small),dtype=np.int64))
    baseline=raw-removed
    _,before=measure(baseline,small)
    options=[(before,[],0)]
    for c in (4,5,6,7,8,9,10):
        for expression,f,complexity in features:
            err=ref-np.floor((baseline+(f.astype(np.int64)<<c))/128+.5)
            mse=float(np.mean(err*err))
            options.append((mse+.000025*complexity,[(c,expression)],complexity))
    options.sort(key=lambda x:x[0]); comp=options[0][1]
    if time.monotonic()>=deadline:break
    trial=len(manifest['trials'])+1;directory=exp/f'trial_{trial:03d}';directory.mkdir(exist_ok=True)
    path=directory/'candidate.py';path.write_text(generate(deletion,comp))
    circuit=ev.load_module(path).build_circuit();circuit.validate()
    cost=float(circuit.gatecost().total);pp=circuit.partial_product_count
    trialraw,_=simulate(circuit,small);metric,mse=measure(trialraw,small)
    row={'trial':trial,'deletions':deletion,'compensation':comp,'proxy_mse':options[0][0],'small_evm':metric,'cost':cost,'slots':pp}
    if metric<-57.45 and not dominated((cost,metric-.3,pp)) and time.monotonic()+4<deadline:
        bigraw,_=simulate(circuit,large);big,_=measure(bigraw,large);row['validation_evm']=big
        if big<-57.52 and not dominated((cost,big-.18,pp)):short.append((cost,big,pp,trial,path))
    manifest['trials'].append(row)
    if trial%5==0:
        print('trial',trial,'elapsed',round(time.monotonic()-start,1),'metric',round(metric,5),'cost',cost,'slots',pp,'short',len(short),flush=True)
        (exp/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('search stopped',len(manifest['trials']),'seconds',time.monotonic()-start,'short',len(short),flush=True)
short.sort(key=lambda x:(x[0]+12*max(0,x[1]+57.75),x[1],x[2]));environment={**os.environ,'OPEN_QUESTION_SOLVER_ROOT':'/home/guoliang/open_question_solver'}
for cost,approx,pp,trial,path in short[:5]:
    gate=json.loads(subprocess.check_output(['python',str(root/'gate_cost.py'),str(path)],env=environment,text=True))
    metrics=json.loads(subprocess.check_output(['python',str(root/'eval.py'),str(path),'--stimulus-file',str(root/'stimulus.npy')],env=environment,text=True))
    triple=(gate['gate_cost'],metrics['evm_db'],gate['partial_product_count']);eligible=triple[1]<-57.6 and not dominated(triple)
    manifest['finalists'].append({'trial':trial,'source':str(path),'gate':gate,'eval':metrics,'eligible':eligible})
    print('FULL',trial,triple,'eligible',eligible,flush=True)
    (exp/'manifest.json').write_text(json.dumps(manifest,indent=2))
choices=[x for x in manifest['finalists'] if x['eligible']];chosen=min(choices,key=lambda x:(x['gate']['gate_cost'],x['eval']['evm_db'],x['gate']['partial_product_count'])) if choices else None
manifest['chosen']=chosen['trial'] if chosen else 'verified_parent';manifest['elapsed_seconds']=time.monotonic()-start
(exp/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('CHOSEN',manifest['chosen'],flush=True)
