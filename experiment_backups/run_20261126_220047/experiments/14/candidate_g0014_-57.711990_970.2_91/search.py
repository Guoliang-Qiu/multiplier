"""Deterministic bounded wide partial-product search; fixed external workload only."""
import json
import time
import importlib.util
import sys
import random
import shutil
import subprocess
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
CLOCK = HERE / 'deadline.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30*60, 'budget_seconds': 1800}, indent=2) + '\n')
CLOCK_DATA = json.loads(CLOCK.read_text())

def time_left():
    return CLOCK_DATA['deadline'] - time.monotonic()

def check_time(estimated_seconds=0):
    return time_left() > estimated_seconds

SEED = 140003
ROOT = HERE.parents[2]
PARENT = HERE / 'parent.py'
STIM = ROOT / 'stimulus.npy'

def load(path):
    spec=importlib.util.spec_from_file_location('wide_trial',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def get_columns(cls):
    c=cls();a,b,d,e,z,o=c.setup()
    return c,c._product_columns(a,b,d,e,z,o)

def error(c, samples):
    raws=np.asarray(c.simulate_many(samples.tolist()),dtype=np.int64)
    ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128
    residual=ref-np.floor(raws/128+.5)
    return float(np.mean(residual**2)),float(np.mean(residual))

def write_trial(deletions, corrections, target):
    source=PARENT.read_text()
    head,tail=source.split('    def _product_columns(self, a, b, c, d, zero, one):',1)
    tail=tail.split('\ndef build_circuit():',1)[1]
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
      '        """Delete indexed original weighted terms and add Boolean correction before compression."""',
      '        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)',
      '        g_0, g_1 = columns[4][1], columns[4][2]',
      '        del columns[4][3]', '        del columns[4][2]', '        del columns[4][1]',
      '        g_4 = self._not(g_1)',
      "        g_5 = self._gate('OR', g_0, g_1)",
      "        g_6 = self._gate('OR', g_0, g_4)",
      '        columns[4].append(g_6)', '        columns[5].append(g_5)',
      '        original = [bucket[:] for bucket in columns]']
    lines.extend(f'        del columns[{col}][{pos}]' for col,pos in sorted(deletions,reverse=True))
    lines.extend(f'        columns[{col}].append({expr})' for col,expr in corrections)
    lines.append('        return columns')
    target.write_text(head+'\n'.join(lines)+'\n\ndef build_circuit():'+tail)

def main():
    if not check_time(90):return
    rng=random.Random(SEED)
    workload=np.load(STIM,mmap_mode='r')
    screen=np.asarray(workload[::256],dtype=np.int64)
    validation=np.asarray(workload[::32],dtype=np.int64)
    cls=load(PARENT).Candidate
    parent=cls()._build_circuit()
    base_mse,_=error(parent,screen)
    snapshot,cols=get_columns(cls)
    slots=[(col,pos) for col in range(4,11) for pos,n in enumerate(cols[col]) if n not in (0,1)]
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    values={k:[] for k in slots}
    for i in range(0,len(screen),64):
        if not check_time(90):return
        chunk=screen[i:i+64].tolist()
        bits=_simulate_packed_values(snapshot,chunk,input_width=9)
        for k in slots:
            node=cols[k[0]][k[1]]
            values[k].extend((bits[node]>>j)&1 for j in range(len(chunk)))
    values={k:np.asarray(v,dtype=np.int64) for k,v in values.items()}
    weighted={k:values[k]*(1<<k[0]) for k in slots}
    (HERE/'original_columns.json').write_text(json.dumps({'parent_slots':parent.partial_product_count,'columns':[[{'position':i,'node':node,'kind':snapshot.nodes[node].kind} for i,node in enumerate(col)] for col in cols],'slot_statistics':[{'slot':k,'weighted_mean':float(weighted[k].mean()),'weighted_std':float(weighted[k].std())} for k in slots]},indent=2)+'\n')
    archive=[r['objectives'] for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
    manifest={'seed':SEED,'clock':CLOCK_DATA,'parent':{'gate_cost':parent.gatecost().total,'evm_db':-57.71198998619433,'partial_product_count':parent.partial_product_count,'screen_mse':base_mse},'archive_objectives':archive,'trials':[],'best':None}
    manifest_file=HERE/'manifest.json'
    ordered=sorted(slots,key=lambda k:(float(np.mean(weighted[k]**2)),k[0],k[1]))
    proposals=[]
    for width in range(1,25):proposals.append(tuple(sorted(ordered[:width])))
    for col in range(4,11):
        group=[k for k in slots if k[0]==col]
        for width in (1,2,3,4,6,8):proposals.append(tuple(sorted(group[:width])))
    for attempt in range(120):
        width=1+attempt%24
        prefix=set(ordered[:width//2]);remaining=list(set(slots)-prefix)
        proposals.append(tuple(sorted(prefix | set(rng.sample(remaining,min(width-len(prefix),len(remaining)))))))
    seen=set();best=None
    trial_dir=HERE/'trials';trial_dir.mkdir(exist_ok=True)
    for deletion in proposals:
        if not check_time(90) or len(manifest['trials'])>=80:break
        if not deletion or deletion in seen:continue
        seen.add(deletion)
        removed=sum((weighted[k] for k in deletion),np.zeros(len(screen),dtype=np.int64))
        proxy=float(np.mean(removed.astype(float)**2)+3*removed.mean()**2-16*len(deletion))
        # Rounding-boundary and signed-bias weighted proxy; broad deletion exploration.
        if len(deletion)>5 and proxy>50000:continue
        options=[[]]
        if deletion:
            for col in sorted(set(k[0] for k in deletion)):
                weight=1<<col
                ranked=[]
                for k in deletion:
                    n=cols[k[0]][k[1]]
                    for expr,mask in [(f'original[{k[0]}][{k[1]}]',values[k]),(f'self._not(original[{k[0]}][{k[1]}])',1-values[k])]:
                        if k[0]==col and expr.startswith('original'):continue
                        residual=removed-weight*mask
                        ranked.append((float(np.mean(residual.astype(float)**2)+4*residual.mean()**2),expr))
                for _,expr in sorted(ranked)[:1]:options.append([(col,expr)])
        for corrections in options[:5]:
            if not check_time(90) or len(manifest['trials'])>=80:break
            idx=len(manifest['trials']);directory=trial_dir/f'{idx:03d}';directory.mkdir(exist_ok=True)
            source=directory/'candidate.py';write_trial(deletion,corrections,source)
            try:
                candidate=load(source).Candidate()._build_circuit();candidate.validate()
                cost=candidate.gatecost().total
                mse,bias=error(candidate,screen)
                record={'index':idx,'deletions':deletion,'observations':[x[1] for x in corrections],'compensation':corrections,'proxy':proxy,'screen_mse':mse,'screen_bias':bias,'gate_cost':cost,'partial_product_count':candidate.partial_product_count}
                if mse<base_mse*1.3 and check_time(90):
                    large,_=error(candidate,validation);record['validation_mse']=large
                    if large<base_mse*1.2 and cost<970 and check_time(80):
                        result=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(source),'--stimulus-file',str(STIM)],capture_output=True,text=True,check=True,timeout=min(65,time_left()-10))
                        record['full']=json.loads(result.stdout)
                        obj=[cost,record['full']['evm_db'],candidate.partial_product_count]
                        record['objectives']=obj
                        record['dominated']=any(all(x<=y+1e-8 for x,y in zip(existing,obj)) for existing in archive)
                        if obj[1]<-57.6 and not record['dominated'] and (best is None or (cost,obj[1],obj[2])<(best['gate_cost'],best['objectives'][1],best['partial_product_count'])):
                            best=record
                            shutil.copyfile(source,HERE/'best_verified.py')
                            manifest['best']=best
                manifest['trials'].append(record)
            except Exception as exc:
                manifest['trials'].append({'index':idx,'deletions':deletion,'compensation':corrections,'error':repr(exc)})
            manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')
            print('trial',idx,'width',len(deletion),'comp',len(corrections),'mse',manifest['trials'][-1].get('screen_mse'),'remaining',round(time_left()),flush=True)
    manifest['finish_remaining_seconds']=time_left()
    manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')
    print('finished',len(manifest['trials']),'best',best,'remaining',time_left(),flush=True)

if __name__ == '__main__':
    main()
