"""Deterministic bounded deletion and pre-compression compensation search."""
import importlib.util, json, pathlib, sys, time, random
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier'); EXP=ROOT/'experiments/7/candidate_g0007_0002'
PARENT=ROOT/'generations/7/candidate_g0007_0002.py'
start=time.monotonic(); deadline=json.loads((EXP/'deadline.json').read_text())['deadline']
sys.path.insert(0,str(ROOT.parent/'open_question_solver'))
src=PARENT.read_text(); boundary='    def _product_columns(self, a, b, c, d, zero, one):'
head=src[:src.index(boundary)];tail=src[src.index('\ndef build_circuit():'):]
def load(path):
    sp=importlib.util.spec_from_file_location('wide_trial',path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
parent=load(PARENT)
class Capture(parent.Candidate):
    def _compress_columns(self):
        self.original=[col[:] for col in self._columns]
        return super()._compress_columns()
base=Capture()._build_circuit();slots=[(c,p) for c in range(4,11) for p,n in enumerate(base.original[c]) if n!=base._one]
data=np.load(ROOT/'stimulus.npy',mmap_mode='r');small=np.asarray(data[::257],dtype=np.int64);large=np.asarray(data[::53],dtype=np.int64)
def measure(circuit,inputs):
    raw=np.asarray(circuit.simulate_many(inputs.tolist()),dtype=np.int64)
    target=(inputs[:,0]*inputs[:,1]+inputs[:,2]*inputs[:,3])/128
    error=target-np.floor(raw/128+0.5)
    return float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(target))),raw
baseline,raw=measure(base,small);larger,_=measure(base,large)
# Compute node signatures for the frozen original pre-compression semantic slots.
v=np.zeros((len(base.nodes),len(small)),dtype=np.uint8);input_map={n:(i//9,i%9) for i,n in enumerate(base.input_ids)}
for i,n in enumerate(base.nodes):
    k=n.kind;t=n.inputs
    if k=='ONE':v[i]=1
    elif i in input_map:
        bus,bit=input_map[i];v[i]=(small[:,bus]>>bit)&1
    elif k=='NOT':v[i]=1-v[t[0]]
    elif k=='AND':v[i]=v[t[0]]&v[t[1]]
    elif k=='OR':v[i]=v[t[0]]|v[t[1]]
    elif k=='XOR':v[i]=v[t[0]]^v[t[1]]
    elif k=='MUX_XOR':a,b,c,d,e=t;v[i]=v[e]^((v[a]&v[b])|(v[c]&v[d]))
index={s:i for i,s in enumerate(slots)};weighted=np.array([v[base.original[c][p]].astype(np.int32)*(1<<c) for c,p in slots]);truth=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
rng=random.Random(7042002)
def proxy(s,delta=0):
    loss=weighted[[index[x] for x in s]].sum(axis=0) if s else 0
    err=truth-np.floor((raw-loss+delta)/128+0.5)
    return float(np.mean(err*err))
rank=sorted(slots,key=lambda s:(s[0],-float(weighted[index[s]].mean()),s[1]));pool=[];seen=set()
def add(s):
    s=tuple(sorted(s))
    if s not in seen and 1<=len(s)<=24:seen.add(s);pool.append(s)
for size in (1,2,3,4,6,8,12,16,20,24):
    for c in range(4,10):add([x for x in slots if x[0]==c][:size])
    add(rank[:size]);add(rank[::3][:size]);add(rank[-size:])
    for repeat in range(4):
        sample=rank[:];rng.shuffle(sample);add(sample[:size])
beam=[()]
for depth in range(1,25):
    if time.monotonic()>=deadline:break
    options=[]
    for state in beam:
        for s in rank[:52]:
            if s not in state:
                trial=tuple(sorted(state+(s,)));options.append((proxy(trial)-.00007*len(trial),trial))
    beam=[s for _,s in sorted(options,key=lambda x:(x[0],x[1]))[:5]]
    for s in beam:
        add(s)
        if depth>=4:
            for j in range(min(3,len(s))):add(s[:j]+s[j+1:])
for restart in range(200):
    if time.monotonic()>=deadline:break
    s=set(rng.choice(pool))
    for step in range(5):
        if time.monotonic()>=deadline:break
        options=[]
        for _ in range(12):
            t=s.copy()
            if t and rng.random()<.6:t.remove(rng.choice(sorted(t)))
            t.add(rng.choice(rank[:60]))
            if len(t)<=24:options.append((proxy(tuple(sorted(t)))-.00005*len(t),t))
        if options:_,s=min(options,key=lambda x:x[0]);add(s)
# A sample-score proxy is only a ranking heuristic, not a certification of complete EVM.
ranked=sorted(pool,key=lambda s:(proxy(s)-.000065*len(s)-.000004*sum(base.nodes[base.original[c][p]].kind=='MUX_XOR' for c,p in s),s))
queue=[]
for size in (1,2,3,4,6,8,12,16,20,24):queue.extend([s for s in ranked if size-1<=len(s)<=size][:5])
queue.extend(ranked[:50]);queue=list(dict.fromkeys(queue));queue.sort(key=lambda s:(len(s),ranked.index(s)))
manifest={'start':json.loads((EXP/'deadline.json').read_text())['start'],'deadline':deadline,'seed':7042002,'parent':{'gate_cost':base.gatecost().total,'partial_product_count':base.partial_product_count,'small_evm_db':baseline,'validation_evm_db':larger,'full_evm_db':-57.84158629896105},'original_columns':{str(c):[{'position':p,'node':n,'kind':base.nodes[n].kind} for p,n in enumerate(base.original[c])] for c in range(11)},'proxy_sets':len(pool),'trials':[]}
def persist():(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
persist()
def compensate(s):
    # Conditional weighted action search over retained original column-slot signals.
    loss=weighted[[index[x] for x in s]].sum(axis=0)
    possible=[x for x in slots if x not in s and x[0]<10]
    actions=[((),np.zeros(len(small),dtype=np.int32),0)]
    for col in range(4,11):
        w=1<<col;actions.append((((col,'one',None),),np.full(len(small),w,dtype=np.int32),0))
        for obs in possible:
            bit=v[base.original[obs[0]][obs[1]]].astype(np.int32)
            actions.extend([(((col,'obs',obs),),w*bit,1),(((col,'not',obs),),w*(1-bit),1)])
    def score(x):
        bits,delta,complexity=x
        err=truth-np.floor((raw-loss+delta)/128+0.5)
        return float(np.mean(err*err)+.000006*complexity+.000005*len(bits))
    best=sorted(actions,key=score)[:6]
    for iteration in range(2):
        if time.monotonic()>=deadline:break
        options=best[:]
        for bits,delta,k in best[:3]:
            if len(bits)>=2:continue
            for action,value,fan in actions[1:]:
                if bits and action[0][0]<=bits[-1][0]:continue
                options.append((bits+action,delta+value,k+fan))
        best=sorted(options,key=score)[:5]
    return [(bits,score((bits,delta,k))) for bits,delta,k in best[:2]]
def generate(s,bits):
    lines=[boundary,'        """Remove original weighted slots; add local conditional compensation."""','        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    for c in sorted({col for col,p in s}):
        for p in sorted((p for col,p in s if col==c),reverse=True):lines.append(f'        del columns[{c}][{p}]')
    for c,kind,obs in bits:
        if kind=='one':expr='one'
        else:
            oc,op=obs;op-=sum(x[0]==oc and x[1]<op for x in s)
            expr=f'columns[{oc}][{op}]'
            if kind=='not':expr=f'self._not({expr})'
        lines.append(f'        columns[{c}].append({expr})')
    return head+'\n'.join(lines+['        return columns',''])+tail
count=0;best=None
for s in queue:
    if count>=80 or time.monotonic()+65>=deadline:break
    for bits,score in compensate(s):
        if count>=80 or time.monotonic()+65>=deadline:break
        count+=1;folder=EXP/'trials'/f'{count:03d}';folder.mkdir(parents=True,exist_ok=True)
        path=folder/'candidate.py';path.write_text(generate(s,bits))
        rec={'index':count,'deletions':s,'observations':[b[2] for b in bits if b[2]],'compensation':bits,'proxy_mse':proxy(s),'compensated_proxy':score,'seed':7042002}
        try:
            cir=load(path).build_circuit();rec['cost']=cir.gatecost().total;rec['partial_product_count']=cir.partial_product_count
            assert cir.partial_product_count==base.partial_product_count-len(s)+len(bits)
            rec['screen_evm_db'],_=measure(cir,small)
            if rec['screen_evm_db'] < -57.58 and (rec['cost']<base.gatecost().total or rec['partial_product_count']<base.partial_product_count):
                if time.monotonic()+50<deadline:
                    rec['validation_evm_db'],_=measure(cir,large)
                    if rec['validation_evm_db'] < -57.60:
                        rec['shortlisted']=True
                        if best is None or (rec['cost'],rec['partial_product_count'],rec['validation_evm_db'])<(best['cost'],best['partial_product_count'],best['validation_evm_db']):best=rec.copy()
        except Exception as exc:rec['error']=repr(exc)
        manifest['trials'].append(rec);(folder/'metrics.json').write_text(json.dumps(rec,indent=2)+'\n');persist()
        if count%10==0:print('trial',count,'remaining',round(deadline-time.monotonic()),'best',best and (best['cost'],best['partial_product_count'],best['validation_evm_db']),flush=True)
manifest['search_finished_monotonic']=time.monotonic();manifest['best_screened']=best;persist()
print('DONE',count,'best',best,'remaining',deadline-time.monotonic(),flush=True)
