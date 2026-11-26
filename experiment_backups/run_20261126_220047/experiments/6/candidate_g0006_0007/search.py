"""Deterministic, deadline-limited wide-column heuristic on fixed stimulus."""
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
ROOT=Path('/home/guoliang/multiplier')
EXP=ROOT/'experiments/6/candidate_g0006_0007'
sys.path.insert(0,'/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
SEED=731923
PARENT=(EXP/'parent.py').read_text()
PREFIX=PARENT.split('    def _product_columns(self, a, b, c, d, zero, one):')[0]
METHOD='''    def _product_columns(self, a, b, c, d, zero, one):
        """Remove original indexed row slots and append local Boolean compensation."""
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        saved = [tuple(row) for row in columns]
        for col, positions in DELETIONS:
            for position in sorted(positions, reverse=True):
                del columns[col][position]
        for col, feature in COMPENSATIONS:
            if feature[0] == 'slot':
                node = saved[feature[1]][feature[2]]
            elif feature[0] == 'input':
                node = (a, b, c, d)[feature[1]][feature[2]]
            elif feature[0] == 'and':
                node = self._and((a,b,c,d)[feature[1]][feature[2]], (a,b,c,d)[feature[3]][feature[4]])
            elif feature[0] == 'or':
                node = self._or((a,b,c,d)[feature[1]][feature[2]], (a,b,c,d)[feature[3]][feature[4]])
            else:
                node = one
            columns[col].append(node)
        return columns

def build_circuit():
    return Candidate()._build_circuit()
'''
BASE={(4,0),(4,2),(4,3)}
BASE_COMP=((4,('slot',4,3)),(5,('slot',4,0)))
def generate(group,comp):
    rows={}
    for col,pos in BASE|set(group):rows.setdefault(col,[]).append(pos)
    constants='\nDELETIONS = '+repr(tuple((c,tuple(sorted(p))) for c,p in sorted(rows.items())))+'\nCOMPENSATIONS = '+repr(BASE_COMP+tuple(comp))+'\n\n'
    return PREFIX.replace('class Candidate(MultiplierCircuit):',constants+'class Candidate(MultiplierCircuit):',1)+METHOD

def load(path,label):
    spec=importlib.util.spec_from_file_location(label,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Candidate()
def simulate(circuit,samples):
    return np.asarray(circuit.simulate_many([tuple(map(int,row)) for row in samples]),dtype=np.int64)
def bits(circuit,node,samples):
    result=[]
    for offset in range(0,len(samples),64):
        chunk=[tuple(map(int,row)) for row in samples[offset:offset+64]]
        packed=_simulate_packed_values(circuit,chunk,input_width=9)[node]
        result.extend((packed>>i)&1 for i in range(len(chunk)))
    return np.asarray(result,dtype=np.int16)
def mse(raw,reference):
    error=reference/128-np.floor(raw/128+.5)
    return float(np.mean(error*error))
def main():
    start=time.monotonic(); deadline=start+30*60
    randomizer=random.Random(SEED)
    samples=np.asarray(np.load(ROOT/'stimulus.npy',mmap_mode='r')[::128],dtype=np.int64)
    validation=np.asarray(np.load(ROOT/'stimulus.npy',mmap_mode='r')[::16],dtype=np.int64)
    reference=samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]
    ref_validation=validation[:,0]*validation[:,1]+validation[:,2]*validation[:,3]
    original=load(EXP/'parent.py','original'); a,b,c,d,z,o=original.setup()
    columns=original._product_columns_before_compensation(a,b,c,d,z,o)
    slots=[(c,p) for c in range(4,11) for p in range(len(columns[c])) if (c,p) not in BASE]
    parent=load(EXP/'parent.py','parent_built')._build_circuit()
    raw=simulate(parent,samples); baseline=mse(raw,reference)
    values={key:bits(original,columns[key[0]][key[1]],samples) for key in slots}
    ranks={key:mse(raw-(1<<key[0])*values[key],reference)-baseline for key in slots}
    ordered=sorted(slots,key=lambda k:(ranks[k],k))
    features={('slot',c,p):values[c,p] for c,p in slots if c<=8}
    for bus in range(4):
        for bit in range(4):features['input',bus,bit]=((samples[:,bus]>>bit)&1).astype(np.int16)
    for bus in (0,2):
        for bit in (0,1):
            x=features['input',bus,bit];y=features['input',bus+1,bit]
            features['and',bus,bit,bus+1,bit]=x&y
            features['or',bus,bit,bus+1,bit]=x|y
    features['one',]=np.ones(len(samples),dtype=np.int16)
    manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'budget_seconds':1800,
              'stimulus':str(ROOT/'stimulus.npy'),'original_columns':{str(c):len(columns[c]) for c in range(11)},
              'parent':{'cost':parent.gatecost().total,'evm_db':-57.90019115841574,'slots':parent.partial_product_count},
              'slot_proxy':{str(k):v for k,v in ranks.items()},'trials':[]}
    proposals=[]
    for n in (1,2,3,4,5,6,8,10,12,16,20,24):
        proposals.extend((tuple(ordered[:n]),tuple(sorted(slots)[:n]),tuple(ordered[::3][:n])))
    for col in range(4,11):
        row=[s for s in ordered if s[0]==col]
        for n in (1,2,3,5,8):proposals.append(tuple(row[:n]))
    for i in range(80):
        if time.monotonic()>=deadline:break
        n=(1,2,3,4,6,8,12,16,20,24)[i%10]
        proposals.append(tuple(randomizer.sample(ordered[:min(len(slots),max(15,3*n))],n)))
    # Small beam with greedy expansion and backward deletion.
    beam=[()]
    for depth in range(1,9):
        if time.monotonic()>=deadline:break
        choices=[]
        for group in beam:
            for key in ordered[:28]:
                if key in group:continue
                proposal=tuple(sorted(group+(key,)))
                estimated=raw-sum((1<<c)*values[c,p] for c,p in proposal)
                choices.append((mse(estimated,reference)-.000015*len(proposal),proposal))
        beam=[v for _,v in sorted(set(choices))[:5]]
        proposals.extend(beam)
        if depth>2:
            proposals.extend(tuple(k for k in group if k!=drop) for group in beam for drop in group[:2])
    seen=set();shortlist=[]
    for proposal in proposals:
        if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
        group=tuple(sorted(set(proposal)))
        if not group or group in seen or len(group)>24:continue
        seen.add(group)
        residual=raw-sum((1<<c)*values[c,p] for c,p in group)
        actions=[]
        for col in range(4,11):
            if time.monotonic()>=deadline:break
            for feature,x in features.items():
                if feature[0]=='slot' and (feature[1],feature[2]) in group:continue
                cost_penalty=.000015 if feature[0] in ('and','or') else .000006
                actions.append((mse(residual+(1<<col)*x,reference)+cost_penalty,col,feature))
        actions.sort(key=lambda action:(action[0],action[1],action[2]))
        options=[()]+[((c,f),) for _,c,f in actions[:3]]
        if actions:
            c,f=actions[0][1:]; r1=residual+(1<<c)*features[f]
            next_actions=sorted((mse(r1+(1<<c2)*features[f2],reference)+.00002,c2,f2)
                                for _,c2,f2 in actions[:25])
            options.append(((c,f),(next_actions[0][1],next_actions[0][2])))
        for comp in options:
            if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
            index=len(manifest['trials']);path=EXP/'trials'/f'trial_{index:03d}.py'
            path.write_text(generate(group,comp))
            try:
                circuit=load(path,f'trial_{index}')._build_circuit()
                cost=float(circuit.gatecost().total)
                broad=mse(simulate(circuit,samples),reference)
                record={'index':index,'file':str(path),'deletions':group,'compensation':comp,
                        'removed_slots':len(group)+3,'compensation_slots':len(comp)+2,
                        'cost':cost,'slots':circuit.partial_product_count,
                        'proxy_mse':mse(residual+sum((1<<c)*features[f] for c,f in comp),reference),
                        'broad_mse':broad}
                if broad<baseline*1.24 and cost<990:
                    if time.monotonic()<deadline-12:
                        record['validation_mse']=mse(simulate(circuit,validation),ref_validation)
                        shortlist.append(record)
                manifest['trials'].append(record)
            except Exception as exc:
                manifest['trials'].append({'index':index,'file':str(path),'error':repr(exc)})
        if len(manifest['trials'])%10==0:
            (EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
            print('progress',len(manifest['trials']),round(time.monotonic()-start,2),flush=True)
    manifest['elapsed_seconds']=time.monotonic()-start
    manifest['shortlist']=sorted(shortlist,key=lambda x:(x['validation_mse'],x['cost']))[:20]
    (EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('FINISHED',len(manifest['trials']),manifest['elapsed_seconds'],
          [(r['index'],r['cost'],r['slots'],r['validation_mse']) for r in manifest['shortlist']],flush=True)
if __name__=='__main__':main()
