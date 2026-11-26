"""Deadline-limited deterministic wide deletion / local Boolean compensation search."""
import importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
start=time.monotonic(); deadline=start+30*60; seed=270007; rng=random.Random(seed)
root=Path('/home/guoliang/multiplier'); exp=root/'experiments/2/candidate_g0002_0007'
sys.path.insert(0,'/home/guoliang/open_question_solver')
spec=importlib.util.spec_from_file_location('parent',exp/'parent.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
stim=np.load(root/'stimulus.npy',mmap_mode='r')
class Trial(mod.Candidate):
    deletion=(); compensation=()
    def _product_columns(self,a,b,c,d,zero,one):
        cols=self._product_columns_before_compensation(a,b,c,d,zero,one)
        original={(col,pos):bit for col,bucket in enumerate(cols) for pos,bit in enumerate(bucket)}
        for col,pos in sorted(self.deletion,reverse=True): del cols[col][pos]
        for col,op,x,y in self.compensation:
            bit=one if op=='one' else (original[x] if op=='id' else self._not(original[x]) if op=='not' else getattr(self,'_'+op)(original[x],original[y]))
            cols[col].append(bit)
        return cols
def build(deletion=(),compensation=()):
    Trial.deletion=tuple(deletion);Trial.compensation=tuple(compensation)
    obj=Trial()._build_circuit();obj.validate();return obj
def metrics(obj,s):
    a,b,c,d=s.T.astype(np.int64); ref=(a*b+c*d)/128
    raw=np.asarray(obj.simulate_many(s.tolist()),dtype=np.float64)
    residual=ref-np.floor(raw/128+0.5)
    return {'gate_cost':obj.gatecost().total,'partial_product_count':obj.partial_product_count,'evm_db':float(20*np.log10(np.linalg.norm(residual)/np.linalg.norm(ref))),'mae':float(np.abs(residual).mean())}
parent=mod.Candidate();a,b,c,d,z,o=parent.setup();cols=parent._product_columns_before_compensation(a,b,c,d,z,o)
slots=[(col,pos) for col in range(4,11) for pos in range(len(cols[col]))]
ix=np.linspace(0,len(stim)-1,4096,dtype=np.int64);screen=np.asarray(stim[ix]);validation=np.asarray(stim[np.linspace(0,len(stim)-1,32768,dtype=np.int64)])
obs={s:np.zeros(len(screen),dtype=np.float64) for s in slots}
for k in range(0,len(screen),64):
    chunk=screen[k:k+64].tolist();vs=_simulate_packed_values(parent,chunk,input_width=9)
    for s in slots:
        v=vs[cols[s[0]][s[1]]]
        obs[s][k:k+len(chunk)]=[(v>>t)&1 for t in range(len(chunk))]
weighted={s:obs[s]*(1<<s[0]) for s in slots}
base=build();base_raw=np.asarray(base.simulate_many(screen.tolist()),dtype=np.float64)
ref=(screen[:,0]*screen[:,1]+screen[:,2]*screen[:,3]).astype(np.float64)
base_err=ref-128*np.floor(base_raw/128+0.5)
def proxy(selection):
    w=sum((weighted[s] for s in selection),np.zeros(len(screen)))
    r=base_err+w; bias=np.mean(r)
    crossing=np.mean(np.floor((base_raw-w)/128+0.5)!=np.floor(base_raw/128+0.5))
    return float(np.mean((r-bias)**2)/16384 +abs(bias)/128*.01+crossing*.01-len(selection)*.0003)
ranking=sorted(slots,key=lambda s:proxy([s]))
sets={}
def offer(seq,label):
    sel=tuple(sorted(set(seq)))
    if 0<len(sel)<=24: sets.setdefault(sel,(proxy(sel),label))
for n in (1,2,3,4,5,6,8,10,12,16,20,24):
    offer(ranking[:n],'weighted-rank');offer(ranking[::2][:n],'sparse-rank')
    for lo in range(4,10):offer([s for s in slots if lo<=s[0]<=lo+2][:n],f'contiguous-{lo}')
for s in slots:
    repeated=[t for t in slots if cols[t[0]][t[1]]==cols[s[0]][s[1]]]
    if len(repeated)>1:offer(repeated,'same-node')
for j in range(90):
    n=rng.choice((3,5,8,12,16,20,24)); offer(rng.sample(ranking[:min(len(ranking),max(n+15,35))],n),'restart')
for initial in ((),tuple(ranking[:2]),tuple(ranking[4:8])):
    sel=set(initial)
    for k in range(24-len(sel)):
        if time.monotonic()>=deadline:break
        sel.add(min((s for s in slots if s not in sel),key=lambda s:proxy(sel|{s})))
        offer(sel,'greedy-beam')
    for k in range(10):
        if time.monotonic()>=deadline or len(sel)<2:break
        sel.remove(min(sel,key=lambda s:proxy(sel-{s})));offer(sel,'backward')
ordered=sorted(((v[0],key,v[1]) for key,v in sets.items()))
selection=[]
for n in (1,2,3,4,5,6,8,10,12,16,20,24):selection.extend([p for p in ordered if len(p[1])==n][:5])
selection.extend(ordered[:35]);selection=list(dict((p[1],p) for p in selection).values());selection.sort(key=lambda p:(len(p[1]),p[0]))
def options(deletion):
    mass=sum((weighted[s] for s in deletion),np.zeros(len(screen)))
    target=mass+base_err
    avail=[s for s in slots if s not in deletion]
    features=sorted(avail,key=lambda s:abs(float(np.mean((obs[s]-np.mean(obs[s]))*(target-np.mean(target))))),reverse=True)[:8]
    actions=[]
    for col in range(4,11):
        actions.append(((col,'one',None,None),np.ones(len(screen))*(1<<col)))
        for x in features:
            actions.append(((col,'id',x,None),obs[x]*(1<<col)))
            actions.append(((col,'not',x,None),(1-obs[x])*(1<<col)))
        for i,x in enumerate(features[:5]):
            for y in features[i+1:5]:
                for op,v in (('and',obs[x]*obs[y]),('or',np.maximum(obs[x],obs[y])),('xor',np.abs(obs[x]-obs[y]))):
                    actions.append(((col,op,x,y),v*(1<<col)))
    chosen=[]; total=np.zeros(len(screen));current=float(np.mean(target**2))
    for i in range(min(8,max(2,len(deletion)//2))):
        if time.monotonic()>=deadline:break
        winner=min(actions,key=lambda pair:np.mean((target-total-pair[1])**2)+100*len(chosen)+(35 if pair[0][1] in ('and','or','xor') else 0))
        value=float(np.mean((target-total-winner[1])**2)+100*len(chosen))
        if value>=current:break
        chosen.append(winner[0]);total+=winner[1];current=value
    return [tuple(chosen),tuple(chosen[:-1]),()]
manifest={'seed':seed,'budget_seconds':1800,'start_monotonic':start,'deadline_monotonic':deadline,'original_columns':[len(x) for x in cols],'parent_screen':metrics(base,screen),'trials':[]}
print('begin',manifest['parent_screen'],'slots',len(slots),flush=True)
best=None
for p,deleted,label in selection:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
    for comp in options(deleted)[:2]:
        if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
        obj=build(deleted,comp);met=metrics(obj,screen)
        record={'deleted':[list(x) for x in deleted],'compensation':[[col,op,x,y] for col,op,x,y in comp],'proxy':p,'pattern':label,'screen':met}
        manifest['trials'].append(record)
        if met['evm_db']<-57.45 and met['gate_cost']<986.2 and met['partial_product_count']<93 and time.monotonic()+80<deadline:
            vm=metrics(obj,validation);record['validation']=vm
            if vm['evm_db']<-57.55 and (best is None or (vm['gate_cost'],vm['partial_product_count'],vm['evm_db']) <(best[0]['gate_cost'],best[0]['partial_product_count'],best[0]['evm_db'])):
                best=(vm,deleted,comp,record);print('best',len(manifest['trials']),vm,flush=True)
        if len(manifest['trials'])%8==0:
            print('trial',len(manifest['trials']),'remaining',deadline-time.monotonic(),flush=True)
            (exp/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['elapsed_seconds']=time.monotonic()-start;manifest['trial_count']=len(manifest['trials'])
if best:
    vm,deleted,comp,record=best; manifest['shortlist']=record
    source=(exp/'parent.py').read_text();left=source.index('    def _product_columns(self, a, b, c, d, zero, one):');right=source.index('\ndef build_circuit():',left)
    lines=['    def _product_columns(self, a, b, c, d, zero, one):','        """Original weighted slot deletions and pre-compression Boolean corrections."""','        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)','        original = {(col, pos): bit for col, bucket in enumerate(columns) for pos, bit in enumerate(bucket)}',f'        for col, pos in {tuple(sorted(deleted,reverse=True))!r}:','            del columns[col][pos]']
    for col,op,x,y in comp:
        expr='one' if op=='one' else f'original[{x!r}]' if op=='id' else f'self._not(original[{x!r}])' if op=='not' else f'self._{op}(original[{x!r}], original[{y!r}])'
        lines.append(f'        columns[{col}].append({expr})')
    lines.extend(['        return columns','']);(exp/'finalist.py').write_text(source[:left]+'\n'.join(lines)+source[right:])
(exp/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('finished',manifest['trial_count'],manifest['elapsed_seconds'],'best',best[0] if best else None,flush=True)
