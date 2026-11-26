"""Deterministic wide deletion search on the fixed external stimulus.
Original monotonic deadline is stored in deadline.json and never reset.
"""
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT/'experiments/15/candidate_g0015_0002'
SOURCE = (EXP/'parent.py').read_text()
START = json.loads((EXP/'deadline.json').read_text())['start']
DEADLINE = json.loads((EXP/'deadline.json').read_text())['deadline']
PREFIX = SOURCE[:SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):')]
PARENT_METHOD = SOURCE[SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):'):SOURCE.index('\ndef build_circuit():')].replace('def _product_columns(', 'def _parent_product_columns(', 1)
RNG = random.Random(150002)
STIM = np.load(ROOT/'stimulus.npy', mmap_mode='r')
SCREEN = STIM[::256].astype(np.int64)
VALID = STIM[::32].astype(np.int64)
ARCHIVE = [tuple(r['objectives']) for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def source(deletions, corrections):
    rows = ['    def _product_columns(self, a, b, c, d, zero, one):',
            '        """Delete original weighted cells and insert local pre-compression compensation."""',
            '        columns = self._parent_product_columns(a, b, c, d, zero, one)']
    required = set(deletions)
    for kind, col, obs in corrections: required.update(obs)
    for col,pos in sorted(required): rows.append(f'        s_{col}_{pos} = columns[{col}][{pos}]')
    for col in sorted({s[0] for s in deletions}):
        for _,pos in sorted((s for s in deletions if s[0]==col),reverse=True):
            rows.append(f'        del columns[{col}][{pos}]')
    for kind,col,obs in corrections:
        if kind == 'one': expr='one'
        elif kind == 'copy': expr='s_%d_%d'%obs[0]
        else:
            x,y=('s_%d_%d'%s for s in obs)
            expr=f'self._{kind}({x}, {y})'
        rows.append(f'        columns[{col}].append({expr})')
    rows += ['        return columns','','def build_circuit():','    return Candidate()._build_circuit()','']
    return PREFIX + PARENT_METHOD + '\n' + '\n'.join(rows)


def score(circuit, sample):
    ref=(sample[:,0]*sample[:,1]+sample[:,2]*sample[:,3]).astype(np.float64)/128
    raw=np.asarray(circuit.simulate_many(sample.tolist()),dtype=np.float64)
    err=ref-np.floor(raw/128+0.5)
    return 20*math.log10(np.linalg.norm(err)/np.linalg.norm(ref))


def dominated(obj):
    return any(all(x<=y for x,y in zip(other,obj)) for other in ARCHIVE)


def main():
    parent=load(EXP/'parent.py','parent_search')
    inst=parent.Candidate()
    a,b,c,d,z,o=inst.setup()
    cols=inst._product_columns(a,b,c,d,z,o)
    slots=[(i,j) for i in range(4,11) for j,n in enumerate(cols[i]) if n not in (z,o)]
    (EXP/'original_slots.json').write_text(json.dumps({'columns':[[{'position':j,'node':n,'kind':inst.nodes[n].kind} for j,n in enumerate(bucket)] for bucket in cols]},indent=2)+'\n')
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    probe=SCREEN[:1024].tolist()
    vectors={s:[] for s in slots}
    for begin in range(0,len(probe),64):
        pack=_simulate_packed_values(inst,probe[begin:begin+64],input_width=9)
        for slot in slots:
            word=pack[cols[slot[0]][slot[1]]]
            vectors[slot].extend((word>>k)&1 for k in range(min(64,len(probe)-begin)))
    bits={s:np.array(v,dtype=np.float32) for s,v in vectors.items()}
    ranked=sorted(slots,key=lambda s:(2**s[0])*float(bits[s].mean()))
    parent_obj=(970.2,-57.71198998619433,91)
    manifest={'start':START,'deadline':DEADLINE,'seed':150002,'parent':parent_obj,'trials':[],'best':None}
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    sets=[]
    for size in (1,2,3,4,5,6,8,10,12,16,20,24):
        sets.extend([ranked[:size], [s for s in ranked if s[0]<=7][:size],
                     sorted(slots,key=lambda s:(s[0],s[1]))[:size],
                     sorted(slots,key=lambda s:(abs(s[0]-6),s[1]))[:size],
                     RNG.sample(slots,size),
                     sorted(slots,key=lambda s:(abs(s[0]-RNG.randint(5,10)),s[1]))[:size]])
    seen=set()
    for deletion in sets:
        if time.monotonic()>=DEADLINE-95 or len(manifest['trials'])>=80: break
        deletion=tuple(sorted(set(deletion)))
        if deletion in seen or not deletion:continue
        seen.add(deletion)
        grouped={}
        for slot in deletion:grouped.setdefault(slot[0],[]).append(slot)
        corrections=[]
        for col,group in grouped.items():
            if len(group)>=2 and len(corrections)<8:
                group.sort(key=lambda s:bits[s].mean(),reverse=True)
                corrections.append(('or',col,tuple(group[:2])))
        options=[[],corrections]
        if len(deletion)<5:
            options += [[('copy',col+1,(group[0],)) for col,group in grouped.items() if col<7][:8]]
        def proxy(option):
            residual=np.zeros(len(probe),dtype=np.float32)
            for s in deletion:residual+=2**s[0]*bits[s]
            for op,col,obs in option:
                signal=bits[obs[0]] if op=='copy' else np.maximum(bits[obs[0]],bits[obs[1]])
                residual-=2**col*signal
            return float(np.mean(residual**2))/128**2 + .001*len(option)-.0002*len(deletion)
        options.sort(key=proxy)
        for option in options[:2 if len(deletion)<5 else 1]:
            if time.monotonic()>=DEADLINE-95 or len(manifest['trials'])>=80:break
            idx=len(manifest['trials']);folder=EXP/f'trial_{idx:03d}';folder.mkdir(exist_ok=True)
            path=folder/'candidate.py';path.write_text(source(deletion,option))
            record={'index':idx,'deletions':deletion,'compensation':option,'proxy':proxy(option),'seed':150002}
            try:
                candidate=load(path,'trial_search_%d'%idx).build_circuit()
                candidate.validate()
                cost=candidate.gatecost().total
                record['screen']={'cost':cost,'slots':candidate.partial_product_count,'evm_db':score(candidate,SCREEN)}
                if record['screen']['evm_db']<-57.3 and cost<=975 and time.monotonic()<DEADLINE-95:
                    record['validation']={'evm_db':score(candidate,VALID)}
                    objective=(cost,record['validation']['evm_db'],candidate.partial_product_count)
                    if objective[1]<-57.63 and not dominated(objective):
                        prior=manifest['best']
                        if prior is None or (objective[2],objective[0],objective[1]) < (prior['objective'][2],prior['objective'][0],prior['objective'][1]):
                            manifest['best']={'trial':idx,'objective':objective}
            except Exception as exc:record['exception']=repr(exc)
            manifest['trials'].append(record)
            (folder/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
            (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print('TRIAL',idx,'size',len(deletion),'result',record.get('screen'),record.get('validation'),'best',manifest['best'],flush=True)
    print('SEARCH_DONE',len(manifest['trials']),manifest['best'],time.monotonic(),flush=True)

if __name__=='__main__':main()
