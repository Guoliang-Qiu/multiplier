"""Bounded deterministic wide partial-product search on the configured workload.

The stored monotonic deadline is never reset. Approximate arithmetic is used only
for ranking; every accepted result uses the actual constructed circuit.
"""
import json, os, sys, time, math, random, importlib.util, subprocess
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier')
EXP=ROOT/'experiments/11/candidate_g0011_0005'
CONF=json.loads((EXP/'deadline.json').read_text())
DEADLINE=CONF['deadline_monotonic']
SEED=CONF['seed']; RNG=random.Random(SEED)
sys.path.insert(0,'/home/guoliang/open_question_solver')
sys.path.insert(0,str(ROOT))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import MultiplierCircuit
from eval import _tap2_metrics
PARENT=EXP/'parent.py'
SPEC=importlib.util.spec_from_file_location('frozen_parent',PARENT)
MOD=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MOD)
PREFIX=PARENT.read_text().split('    def _product_columns(self, a, b, c, d, zero, one):')[0]
SOURCE_TAIL='\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
ARCH=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
POP=[r['objectives'] for r in ARCH['records']]
DATA=np.load(ROOT/'stimulus.npy',mmap_mode='r')
# Both subsets are deterministic slices of the single externally supplied stimulus.
SCREEN=DATA[::512].copy(); VALID=DATA[::64].copy()
MANIFEST={'seed':SEED,'start_monotonic':CONF['start_monotonic'],'deadline_monotonic':DEADLINE,
          'parent':str(PARENT),'parent_metrics':{'gate_cost':1010.6,'evm_db':-58.18330682718984,'partial_product_count':93},
          'population':POP,'trials':[],'finalists':[]}
def save(): (EXP/'manifest.json').write_text(json.dumps(MANIFEST,indent=2)+'\n')
def alive(reserve=0): return time.monotonic()+reserve<DEADLINE

def inputs(samples): return [tuple(map(int,row)) for row in samples]
def signal_values(c, samples):
    """Vectorized evaluation of the existing semantic precompression DAG."""
    n=len(samples); v=[None]*len(c.nodes)
    for bus in range(4):
        for bit in range(9): v[c.input_ids[bus*9+bit]]=((samples[:,bus]>>bit)&1).astype(np.int8)
    z=np.zeros(n,dtype=np.int8);o=np.ones(n,dtype=np.int8)
    for i,node in enumerate(c.nodes):
        if v[i] is not None: continue
        x=[v[j] for j in node.inputs]
        if node.kind=='ZERO':v[i]=z
        elif node.kind=='ONE':v[i]=o
        elif node.kind=='AND':v[i]=x[0]&x[1]
        elif node.kind=='OR':v[i]=x[0]|x[1]
        elif node.kind=='XOR':v[i]=x[0]^x[1]
        elif node.kind=='NOT':v[i]=1-x[0]
        elif node.kind=='MUX_XOR':v[i]=x[4]^((x[0]&x[1])|(x[2]&x[3]))
        else:raise ValueError(node.kind)
    return v

def source(deletions, compensation):
    s=PREFIX+'    def _product_columns(self, a, b, c, d, zero, one):\n'
    s+='        """Mutate real original slots before inherited compression; local observations only."""\n'
    s+='        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)\n'
    s+='        del columns[4][6]\n        columns[4].append(one)\n'
    observed=sorted(set(ref for kind,col,ident in compensation for ref in
                        ((ident,) if kind in ('slot','not') else
                         ident if kind in ('and','or','xor') else ())))
    for j,(col,pos) in enumerate(observed): s+=f'        obs_{j} = columns[{col}][{pos}]\n'
    mapping={p:j for j,p in enumerate(observed)}
    for col,pos in sorted(deletions,reverse=True):s+=f'        del columns[{col}][{pos}]\n'
    for term in compensation:
        kind,col,ref=term
        if kind=='one': e='one'
        elif kind=='slot':e=f'obs_{mapping[ref]}'
        elif kind=='not':e=f'self._not(obs_{mapping[ref]})'
        elif kind in ('and','or','xor'):
            x,y=ref;e=f'self._{kind}(obs_{mapping[x]}, obs_{mapping[y]})'
        else:raise ValueError(term)
        s+=f'        columns[{col}].append({e})\n'
    return s+'        return columns\n'+SOURCE_TAIL

def rounded_loss(raw,ref):
    err=ref-np.floor(raw/128.+0.5)
    return float(np.mean(err*err))

def main():
    existing=json.loads((EXP/'manifest.json').read_text()) if (EXP/'manifest.json').exists() else {}
    MANIFEST['trials']=existing.get('trials',[])
    save()
    p=MOD.Candidate(); a,b,c,d,z,o=p.setup(); columns=p._product_columns(a,b,c,d,z,o)
    slots=[(col,pos,node) for col,bucket in enumerate(columns) if col<=10 for pos,node in enumerate(bucket) if node not in (z,o)]
    MANIFEST['original_columns']=[len(x) for x in columns]
    MANIFEST['eligible_slots']=[{'column':col,'position':pos,'node':node} for col,pos,node in slots]
    save()
    parent=MOD.build_circuit()
    base=np.asarray(parent.simulate_many(inputs(SCREEN)),dtype=np.float64)
    ref=(SCREEN[:,0]*SCREEN[:,1]+SCREEN[:,2]*SCREEN[:,3])/128.
    vals=signal_values(p,SCREEN)
    rawslot={(col,pos): vals[node].astype(np.float64)*(1<<col) for col,pos,node in slots}
    # Estimate cone cost by counting nodes exclusively reachable from a selected slot.
    occurrences={}
    for bucket in columns:
        for node in bucket:occurrences[node]=occurrences.get(node,0)+1
    score=[]
    for col,pos,node in slots:
        arr=rawslot[col,pos]
        bias=float(arr.mean());variance=float(arr.var())
        crossing=float(np.mean(np.floor(base/128+.5)!=np.floor((base-arr)/128+.5)))
        savings=(2.0 if occurrences[node]==1 else .5) + (2. if col>=7 else 0)
        score.append(((col,pos),savings,bias,variance,crossing))
    MANIFEST['slot_estimates']=[{'slot':x,'cone_savings_proxy':s,'bias_raw':b,'variance_raw':v,'rounding_crossing':c} for x,s,b,v,c in score]
    save()
    ranked=sorted(score,key=lambda row:(row[4]*4+row[3]/15000-row[1]*.02,row[0]))
    keys=[r[0] for r in ranked]
    # Start with low-bit, bias-ranked, same-node, and sparse mixed-column seeds.
    bycol={col:[x for x in keys if x[0]==col] for col in range(3,11)}
    patterns=[]
    for col in range(3,10):
        for count in (1,2,3,4,6,8):patterns.append(tuple(bycol[col][:count]))
    for count in (2,4,6,8,10,12,16,20,24):
        patterns.append(tuple(keys[:count]))
        patterns.append(tuple(keys[i] for i in range(0,min(len(keys),count*3),3))[:count])
    bynode={}
    for col,pos,node in slots:bynode.setdefault(node,[]).append((col,pos))
    for group in bynode.values():
        if len(group)>1:patterns.append(tuple(group[:24]))
    for restart in range(14):
        if not alive():break
        choices=keys[:max(12,min(len(keys),24+restart*3))]
        rng=RNG.sample(choices,min(len(choices),RNG.choice((3,5,8,12,16,20,24))))
        patterns.append(tuple(rng))
    # Seeded forward/backward coordinate search on arithmetic-rounding proxy.
    def loss_of(ds):
        raw=base-sum((rawslot[k] for k in ds),np.zeros(len(base)))
        return rounded_loss(raw,ref)
    for length in (4,8,12,16,20,24):
        if not alive():break
        chosen=[]
        for step in range(length):
            if not alive():break
            pool=[k for k in keys[:min(len(keys),48)] if k not in chosen]
            if not pool:break
            winner=min(pool,key=lambda k:(loss_of(chosen+[k])-.0008*len(chosen),k))
            chosen.append(winner)
        patterns.append(tuple(chosen))
        if len(chosen)>3:
            backward=chosen.copy()
            while len(backward)>max(2,length//2) and alive():
                drop=min(backward,key=lambda k:loss_of([x for x in backward if x!=k]))
                backward.remove(drop)
            patterns.append(tuple(backward))
    patterns=list(dict.fromkeys(tuple(sorted(set(p))) for p in patterns if p and len(set(p))<=24))
    # Beam ordering across deletion sizes balances loss, slot savings and diversity.
    patterns.sort(key=lambda ds:(loss_of(ds)-.0008*len(ds),-len(ds),ds))
    # Hard cap on actual built candidate configurations, not on cheap proxy combinations.
    shortlist=[]; count=len(MANIFEST['trials'])
    for ds in patterns[count:]:
        if count>=80 or not alive(100):break
        # Feature ranking uses retained weighted semantic signals, not node numbers in final source.
        remaining=[(col,pos,node) for col,pos,node in slots if (col,pos) not in ds]
        raw=base-sum((rawslot[k] for k in ds),np.zeros(len(base)))
        obs=sorted(remaining,key=lambda t:abs(float(np.mean((ref-np.floor(raw/128+.5))*vals[t[2]]))),reverse=True)[:10]
        feats=[('one',None,np.ones(len(base),dtype=np.int8))]
        feats += [('slot',(col,pos),vals[node]) for col,pos,node in obs]
        for i in range(min(5,len(obs))):
            for j in range(i+1,min(5,len(obs))):
                u,v=obs[i],obs[j]
                for op in ('and','or','xor'):
                    arr={'and':np.bitwise_and,'or':np.bitwise_or,'xor':np.bitwise_xor}[op](vals[u[2]],vals[v[2]])
                    feats.append((op,((u[0],u[1]),(v[0],v[1])),arr))
        # Coordinate-descent compensation; local cost penalty, repeated and sparse columns permitted.
        terms=[]; corrected=raw.copy(); old=rounded_loss(raw,ref)
        for iteration in range(4):
            if not alive(60):break
            choices=[]
            for kind,ident,signal in feats:
                for col in range(3,12):
                    nextloss=rounded_loss(corrected+signal.astype(np.float64)*(1<<col),ref)
                    penalty=(.00015 if kind=='one' else .0005 if kind=='slot' else .0015)
                    choices.append((nextloss+penalty, nextloss,(kind,col,ident),signal.astype(np.float64)*(1<<col)))
            if not choices:break
            best=min(choices,key=lambda x:(x[0],str(x[2])))
            if best[0]>=old-0.00005:break
            old=best[1];corrected+=best[3];terms.append(best[2])
        proxy={'rounded_mse':rounded_loss(corrected,ref),'predicted_removed_slots':len(ds),
               'residual_bias_raw':float(np.mean((SCREEN[:,0]*SCREEN[:,1]+SCREEN[:,2]*SCREEN[:,3])-corrected)),
               'residual_variance_raw':float(np.var((SCREEN[:,0]*SCREEN[:,1]+SCREEN[:,2]*SCREEN[:,3])-corrected)),
               'quantization_crossings':float(np.mean(np.floor(base/128+.5)!=np.floor(corrected/128+.5))),
               'compensation_complexity':len(terms)}
        trialdir=EXP/'trials'/f'{count:03d}';trialdir.mkdir(parents=True,exist_ok=True)
        path=trialdir/'candidate.py';path.write_text(source(ds,terms))
        count+=1
        record={'id':count-1,'deletions':[list(x) for x in ds], 'observations':[list(x[:2]) for x in obs],
                'compensation':terms,'proxy':proxy,'path':str(path)}
        try:
            spec=importlib.util.spec_from_file_location('trial_candidate',path)
            m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
            c=m.build_circuit();c.validate();cost=c.gatecost().total
            r=np.asarray(c.simulate_many(inputs(SCREEN)))
            met=_tap2_metrics(r,*SCREEN.T)
            record['screen']={'gate_cost':cost,'partial_product_count':c.partial_product_count,'evm_db':met['evm_db'],'mae':met['mae']}
            # Compare complete population only after a larger subset survives.
            if met['evm_db'] < -57.43 and (cost<1000 or c.partial_product_count<91) and alive(45):
                rv=np.asarray(c.simulate_many(inputs(VALID)))
                mv=_tap2_metrics(rv,*VALID.T)
                record['validation']={'evm_db':mv['evm_db'],'mae':mv['mae']}
                if mv['evm_db']< -57.53 and not any((q[0]<=cost and q[1]<=mv['evm_db']-.12 and q[2]<=c.partial_product_count) for q in POP):
                    shortlist.append(record)
        except Exception as e:record['error']=repr(e)
        MANIFEST['trials'].append(record)
        if count%5==0:save();print('trial',count,'time remaining',round(DEADLINE-time.monotonic(),1),'screen',record.get('screen'),flush=True)
    save()
    shortlist.sort(key=lambda r:(r['validation']['evm_db'],r['screen']['gate_cost'],r['screen']['partial_product_count']))
    MANIFEST['shortlist_ids']=[x['id'] for x in shortlist]
    save()
    print('FINISHED',count,'shortlist',MANIFEST['shortlist_ids'],'remaining',DEADLINE-time.monotonic(),flush=True)
if __name__=='__main__':main()
