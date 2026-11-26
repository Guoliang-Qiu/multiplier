"""Deterministic wide deletion search on fixed stimulus, persistent deadline."""
import json, pathlib, random, sys, time
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier'); EXP=ROOT/'experiments/11/candidate_g0011_0000'
sys.path[:0]=['/home/guoliang/open_question_solver',str(ROOT)]
from eval import load_module,_tap2_metrics
D=json.loads((EXP/'deadline.json').read_text()); deadline=D['deadline']; seed=D['seed']; rng=random.Random(seed)
src=(EXP/'parent.py').read_text(); P=load_module(EXP/'parent.py')
class Inspect(P.Candidate):
    def _compress_columns(self):
        self.original=[b[:] for b in self._columns]
        super()._compress_columns()
p=Inspect()._build_circuit(); data=np.load(ROOT/'stimulus.npy',mmap_mode='r'); xs=np.asarray(data[np.linspace(0,len(data)-1,4096,dtype=int)])
# Compute original-column semantic signals on the fixed workload.
def values(c,x):
    v=np.zeros((len(c.nodes),len(x)),dtype=np.uint8)
    for bus in range(4):
        for bit,n in enumerate(c.input_ids[bus*9:bus*9+9]):v[n]=((x[:,bus]>>bit)&1)
    for i,n in enumerate(c.nodes):
        z=n.inputs;k=n.kind
        if k=='ONE':v[i]=1
        elif k=='NOT':v[i]=1-v[z[0]]
        elif k=='AND':v[i]=v[z[0]]&v[z[1]]
        elif k=='OR':v[i]=v[z[0]]|v[z[1]]
        elif k=='XOR':v[i]=v[z[0]]^v[z[1]]
        elif k=='MUX_XOR':v[i]=v[z[4]]^((v[z[0]]&v[z[1]])|(v[z[2]]&v[z[3]]))
    return v
V=values(p,xs); raw=sum((V[n].astype(np.int64)<<col) for col,n in enumerate(p.output_ids));raw=np.where(raw>=2**18,raw-2**19,raw)
ref=(xs[:,0]*xs[:,1]+xs[:,2]*xs[:,3])/128
slots=[(col,pos,n,V[n].astype(np.int64)<<col) for col,b in enumerate(p.original[:11]) for pos,n in enumerate(b) if n not in (p._zero,p._one)]
(EXP/'original_columns.json').write_text(json.dumps([[{'position':j,'node':n,'kind':p.nodes[n].kind} for j,n in enumerate(b)] for b in p.original],indent=2))
# Use retained original nodes as low-fanin predicates, and constant offsets.
obs=[(col,pos,n,V[n].astype(np.int64)) for col,b in enumerate(p.original[:10]) for pos,n in enumerate(b) if n not in (p._zero,p._one)]
obs=sorted(obs,key=lambda t:(t[0],t[1]))[:55]
def proxy(group):
    delta=sum((slots[i][3] for i in group),np.zeros(len(xs),dtype=np.int64))
    err=ref-np.floor((raw-delta)/128+.5)
    return float(np.mean(err*err)+.001*abs(np.mean(err))-.00010*len(group))
def compensate(group):
    delta=sum((slots[i][3] for i in group),np.zeros(len(xs),dtype=np.int64)); pred=raw-delta
    removed={(slots[i][0],slots[i][1]) for i in group}
    actions=[(col,('one',),np.ones(len(xs),dtype=np.int64)) for col in range(2,11)]
    for c,pos,n,v in obs:
        if (c,pos) in removed:continue
        for col in range(max(2,c),min(11,max(2,c)+4)):actions.append((col,('node',c,pos),v))
    # Pairwise shared AND and OR predicates, with at most two input cones.
    available=[o for o in obs[:18] if (o[0],o[1]) not in removed]
    for i,(c,j,n,v) in enumerate(available):
        for d,k,m,w in available[i+1:]:
            if n==m:continue
            for col in range(max(2,c,d),min(10,max(2,c,d)+2)):
                actions.append((col,('and',c,j,d,k),v&w))
                actions.append((col,('or',c,j,d,k),v|w))
    selected=[]
    def s(r):
        e=ref-np.floor(r/128+.5)
        return float(np.mean(e*e))
    best=s(pred)
    for step in range(6):
        if time.monotonic()>=deadline:break
        chosen=None; target=best
        for col,desc,v in actions:
            if (col,desc) in [(a,b) for a,b,_ in selected]:continue
            score=s(pred+(v<<col)) + .00002*(step+1)+(.00002 if desc[0] in ('or','and') else 0)
            if score<target-1e-8:target=score;chosen=(col,desc,v)
        if chosen is None:break
        selected.append(chosen);pred+=(chosen[2]<<chosen[0]);best=s(pred)
    return [(c,d) for c,d,_ in selected],best
prefix=src[:src.index('    def _product_columns(self, a, b, c, d, zero, one):',src.index('    def _build_outputs(self):'))]
parent_product_start=src.index('    def _product_columns(self, a, b, c, d, zero, one):',src.index('    def _build_outputs(self):'))
parent_product_end=src.index('        return columns',parent_product_start)
parent_product_prelude=src[parent_product_start:parent_product_end]
def source(group,comp):
    deleted=sorted([(slots[i][0],slots[i][1]) for i in group],reverse=True)
    # Positions within a column must be removed in reverse order; columns themselves
    # can be handled in any order, but retaining canonical reverse order is clearer.
    lines=['        # Delete original weighted slots in reverse positional order.']+[f'        del columns[{c}][{j}]' for c,j in deleted]
    def retained(c,j):
        assert (c,j) not in deleted
        return f'columns[{c}][{j-sum(x==c and y<j for x,y in deleted)}]'
    for col,desc in comp:
        if desc[0]=='one':expr='one'
        elif desc[0]=='node':expr=retained(*desc[1:])
        else:expr=f'self._{desc[0]}({retained(*desc[1:3])}, {retained(*desc[3:5])})'
        lines.append(f'        columns[{col}].append({expr})')
    return prefix+parent_product_prelude+'\n'.join(lines)+'\n        return columns\n\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
def trial(group,num):
    comp,pred=compensate(group)
    if time.monotonic()>=deadline:return None
    directory=EXP/'trials'/f'trial_{num:03d}';directory.mkdir(parents=True,exist_ok=True)
    path=directory/'candidate.py';path.write_text(source(group,comp))
    try:
        c=load_module(path).build_circuit();c.validate();cost=c.gatecost().total
        screen=_tap2_metrics(c.simulate_many(xs[:2048].tolist()),*xs[:2048].T)['evm_db']
        r={'trial':num,'source':str(path),'deletions':[(slots[i][0],slots[i][1]) for i in group], 'observations':comp,
           'compensated_proxy':pred,'proxy':proxy(group),'screen_evm':screen,'cost':cost,'slots':c.partial_product_count,'seed':seed}
        if screen<-57.4 and cost<1020:
            x=np.asarray(data[np.linspace(0,len(data)-1,32768,dtype=int)])
            r['validation_evm']=_tap2_metrics(c.simulate_many(x.tolist()),*x.T)['evm_db']
    except Exception as e:r={'trial':num,'source':str(path),'failure':repr(e)}
    (directory/'metrics.json').write_text(json.dumps(r,indent=2));return r
manifest=json.loads((EXP/'manifest.json').read_text()) if (EXP/'manifest.json').exists() else {'start':D['start'],'deadline':deadline,'seed':seed,'parent':{'gate_cost':1019.0,'evm_db':-58.291617784559755,'partial_product_count':97},'trials':[],'finalists':[],'slot_statistics':[(c,j,n,float(V[n].mean())) for c,j,n,_ in slots]}
rank=sorted(range(len(slots)),key=lambda i:(slots[i][0],abs(V[slots[i][2]].mean()-.5),slots[i][1]))
beam=[tuple()];seen=set()
for size in range(1,25):
    if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
    pool=[]
    for prev in beam[:10]:
        candidates=rank[:min(len(rank),45+size*3)];rng.shuffle(candidates)
        for i in candidates[:45]:
            if i not in prev:
                g=tuple(sorted((*prev,i)));pool.append((proxy(g),g))
    pool.sort();beam=[]
    for _,g in pool:
        if g not in seen:seen.add(g);beam.append(g)
        if len(beam)>=12:break
    if not beam:break
    if size>=5 and size%3==0:
        for g in beam[:3]:
            h=tuple(sorted((set(g)-{rng.choice(g)})|{rng.choice(rank[:65])}))
            if len(h)==size:beam.append(h)
    for g in beam[:3 if size<8 else 2]:
        if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
        result=trial(g,len(manifest['trials']))
        if result is None:break
        manifest['trials'].append(result)
        if result.get('validation_evm',0)<-57.6 and result.get('cost',float('inf'))<1019 and result.get('slots',1000)<97:manifest['finalists'].append(result)
        manifest['elapsed']=time.monotonic()-D['start'];(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
        print('trial',result['trial'],'size',size,'cost',result.get('cost'),'screen',result.get('screen_evm'),'validation',result.get('validation_evm'),flush=True)
print('FINISHED',len(manifest['trials']),'finalists',len(manifest['finalists']),'elapsed',time.monotonic()-D['start'],flush=True)
