"""Deterministic, deadline-limited original-slot deletion and compensation search."""
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
root = Path('/home/guoliang/multiplier')
here = root / 'experiments/2/candidate_g0002_0002'
src = (here/'parent.py').read_text()
sys.path.insert(0, '/home/guoliang/open_question_solver')
seed = 240219
rng = random.Random(seed)
work = np.load(root/'stimulus.npy', mmap_mode='r')
perm = np.random.default_rng(seed).permutation(len(work))
small = np.asarray(work[perm[:4096]])
large = np.asarray(work[perm[:32768]])
trials = here/'trials'
trials.mkdir(exist_ok=True)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

parent = load(here/'parent.py','frozen_parent')
class Observe(parent.Candidate):
    def _product_columns(self,a,b,c,d,zero,one):
        self.original = self._product_columns_before_compensation(a,b,c,d,zero,one)
        return super()._product_columns(a,b,c,d,zero,one)
base = Observe()._build_circuit()
original = base.original
old_removed = {(3,0),(3,1),(4,1)}
slots = [(c,p) for c in range(3,11) for p,n in enumerate(original[c])
         if (c,p) not in old_removed and n not in (base._zero,base._one)]

# Vectorized evaluator of existing circuit nodes; never rebuild/replay a DAG.
def simulate(circuit, samples, selected=()):
    vals = [None]*len(circuit.nodes)
    for bus in range(4):
        for bit in range(9):
            vals[circuit.input_ids[9*bus+bit]] = ((samples[:,bus]>>bit)&1).astype(np.uint8)
    leaves = set(circuit.input_ids)
    z = np.zeros(len(samples),dtype=np.uint8)
    for i,node in enumerate(circuit.nodes):
        if i in leaves: continue
        kind=node.kind
        args=[vals[j] for j in node.inputs]
        if kind=='ZERO': val=z
        elif kind=='ONE': val=z+1
        elif kind=='AND': val=args[0]&args[1]
        elif kind=='OR': val=args[0]|args[1]
        elif kind=='XOR': val=args[0]^args[1]
        elif kind=='NOT': val=args[0]^1
        elif kind=='MUX_XOR': val=args[4]^((args[0]&args[1])|(args[2]&args[3]))
        else: raise ValueError(kind)
        vals[i]=val
    raw=np.zeros(len(samples),dtype=np.int64)
    for bit,n in enumerate(circuit.output_ids): raw+=vals[n].astype(np.int64)<<bit
    raw-=((raw>>18)&1)<<19
    return raw,[vals[n] for n in selected]

ref=lambda x:(x[:,0]*x[:,1]+x[:,2]*x[:,3])/128
rs=ref(small)
rl=ref(large)
raw,bitvals=simulate(base,small,[original[c][p] for c,p in slots])
weighted={s:bitvals[i].astype(np.int32)*(1<<s[0]) for i,s in enumerate(slots)}
observations={}  # Input bits avoid accidentally indexing parent-shifted original slots.
observations.update({('bit',bus,bit):((small[:,bus]>>bit)&1).astype(np.int32)
              for bus in range(4) for bit in range(7)})
def expr(key):
    if key[0]=='slot': return 'original[%d][%d]'%(key[1],key[2])
    return 'abcd'[key[1]]+'[%d]'%key[2]

def proxy(ds):
    delta=sum((weighted[s] for s in ds),np.zeros(len(small),dtype=np.int32))
    err=rs-(raw-delta+64)//128
    # Weighted error, boundary crossing, residual bias, deletion/cone savings.
    return float(np.mean(err*err)+.00001*abs(np.mean(delta))
                 +.0001*np.mean(((raw-delta+64)//128)!=((raw+64)//128))
                 -.00008*len(ds)-.00001*sum(s[0] for s in ds))

def compensate(ds):
    delta=sum((weighted[s] for s in ds),np.zeros(len(small),dtype=np.int32))
    estimate=raw-delta
    residual=rs-(estimate+64)//128
    best=(float(np.mean(residual*residual)),None)
    ranked=sorted(observations,key=lambda k:-abs(float(np.mean(residual*(observations[k]-.5)))))[:8]
    for col in (4,5,6,7,8,9,10):
        if time.monotonic()>=deadline: break
        action=1<<col
        choices=[(np.ones(len(small),dtype=np.int32),'one','constant',.00002)]
        choices += [(observations[k],expr(k),str(k),.00004) for k in observations]
        for k in ranked:
            for l in ranked:
                if k>=l: continue
                for operation,method in (('&','_and'),('|','_or'),('^','_xor')):
                    a,b=observations[k],observations[l]
                    v={'&':a&b,'|':a|b,'^':a^b}[operation]
                    choices.append((v,'self.%s(%s, %s)'%(method,expr(k),expr(l)),
                                    str((k,operation,l)),.00015))
        for v,e,label,penalty in choices:
            score=float(np.mean((rs-(estimate+action*v+64)//128)**2))+penalty
            if score<best[0]: best=(score,(col,e,label))
    return best[1]

anchor='        return columns\n\ndef build_circuit():'
assert src.count(anchor)==1
# A local array snapshot is only a set of pre-compression semantic signals;
# no compression or output computation occurs during product construction.
def generate(ds,correction):
    lines=['        # Capture original partial-product signals before local deletions.',
           '        original = [list(bucket) for bucket in columns]']
    # Parent's original deletions already executed. Correct for only those
    # original positions, and delete in descending original-position order.
    for c in sorted({c for c,p in ds}):
        for _,p in sorted((s for s in ds if s[0]==c),reverse=True):
            shifted=p-sum(cc==c and pp<p for cc,pp in old_removed)
            lines.append('        del columns[%d][%d]  # original (%d, %d)'%(c,shifted,c,p))
    if correction:
        c,e,label=correction
        lines.append('        # Explicit local correction from '+label)
        lines.append('        columns[%d].append(%s)'%(c,e))
    return src.replace(anchor,'\n'.join(lines)+'\n'+anchor)

manifest={'seed':seed,'deadline_seconds':1800,'start_monotonic':start,
          'original_column_lengths':[len(x) for x in original],
          'parent':{'gate_cost':997.8,'evm_db':-57.99331559074916,'partial_product_count':93},
          'original_parent_deletions':sorted(old_removed),'trials':[]}
seen=set()
best=None

def attempt(ds):
    global best
    ds=tuple(sorted(set(ds)))
    if ds in seen or len(seen)>=80 or len(ds)+3>24 or time.monotonic()>=deadline: return
    seen.add(ds)
    correction=compensate(ds)
    num=len(seen)
    directory=trials/('trial_%03d'%num)
    directory.mkdir(exist_ok=True)
    file=directory/'candidate.py'
    file.write_text(generate(ds,correction))
    rec={'index':num,'original_deletions':ds,'removed_including_parent':len(ds)+3,
         'compensation':correction,'proxy':proxy(ds),'source':str(file)}
    try:
        circuit=load(file,'trial_%03d'%num).build_circuit()
        circuit.validate()
        rec.update(gate_cost=circuit.gatecost().total,partial_product_count=circuit.partial_product_count)
        if rec['gate_cost']<997.8 or rec['partial_product_count']<93:
            output,_=simulate(circuit,small)
            mse=np.mean((rs-(output+64)//128)**2)
            rec['screen_evm_db']=float(10*np.log10(mse/np.mean(rs**2)))
            if rec['screen_evm_db']<-57.2 and time.monotonic()<deadline-70:
                output,_=simulate(circuit,large)
                mse=np.mean((rl-(output+64)//128)**2)
                rec['validation_evm_db']=float(10*np.log10(mse/np.mean(rl**2)))
                if rec['validation_evm_db']<-57.48 and time.monotonic()<deadline-65:
                    proc=subprocess.run([sys.executable,str(root/'eval.py'),str(file),
                       '--stimulus-file',str(root/'stimulus.npy')],
                       env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver'),
                       capture_output=True,text=True,timeout=min(65,deadline-time.monotonic()-3))
                    if proc.returncode: rec['error']=proc.stderr[-1000:]
                    else:
                        rec['full_eval']=json.loads(proc.stdout)
                        evm=rec['full_eval']['evm_db']
                        # The full 16-point archive is checked at finalization.
                        if evm<-57.6 and (best is None or
                            (rec['gate_cost'],evm,rec['partial_product_count'])<
                            (best['gate_cost'],best['full_eval']['evm_db'],best['partial_product_count'])):
                            best=rec
                            (here/'best_completed.json').write_text(json.dumps(rec,indent=2))
    except Exception as exc: rec['error']=str(exc)
    manifest['trials'].append(rec)
    (here/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('trial',num,'size',len(ds),'cost',rec.get('gate_cost'),
          'evm',rec.get('full_eval',{}).get('evm_db',rec.get('validation_evm_db',rec.get('screen_evm_db'))),flush=True)

ranked=sorted(slots,key=lambda s:(proxy((s,)),s))
styles=[ranked,sorted(slots),sorted(slots,key=lambda s:(s[1],s[0])),
        sorted(slots,key=lambda s:(abs(float(np.mean(weighted[s]))),s)),
        sorted(slots,key=lambda s:(-float(np.var(weighted[s])),s))]
for style in styles:
    for size in (1,2,3,4,6,8,12,16,20):
        if time.monotonic()>=deadline or len(seen)>=80: break
        selected=[]
        for depth in range(size):
            if time.monotonic()>=deadline: break
            options=[s for s in style[:30+depth] if s not in selected]
            if options: selected.append(min(options,key=lambda s:proxy(selected+[s])))
        if len(selected)==size: attempt(selected)
for restart in range(100):
    if time.monotonic()>=deadline or len(seen)>=80: break
    chosen=set(rng.sample(slots,min((2,4,7,10,14,18,20)[restart%7],len(slots))))
    for iteration in range(15):
        if time.monotonic()>=deadline: break
        options=[chosen-{s} for s in chosen]
        options += [chosen|{s} for s in rng.sample(slots,min(8,len(slots))) if len(chosen)<20]
        if not options: break
        new=min(options,key=proxy)
        if proxy(new)>=proxy(chosen): break
        chosen=new
    if chosen: attempt(chosen)
manifest['elapsed_seconds']=time.monotonic()-start
manifest['best_trial']=best['index'] if best else None
(here/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('DONE',manifest['elapsed_seconds'],'best',manifest['best_trial'],flush=True)
