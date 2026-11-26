"""Screen all single-slot deletions and deterministic multi-slot extensions."""
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'open_question_solver'))
import eval as evaluator
state=json.loads((HERE/'search_state.json').read_text()); deadline=state['deadline']
spec=importlib.util.spec_from_file_location('frozen',HERE/'parent.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class Probe(mod.Candidate):
    def _compress_columns(self):
        self.original_columns=[c.copy() for c in self._columns]
        super()._compress_columns()
p=Probe()._build_circuit(); cols=p.original_columns
slots=[(col,pos) for col in range(4,11) for pos in range(len(cols[col]))]
samples=np.load(ROOT/'stimulus.npy',mmap_mode='r');screen=np.asarray(samples[::128],dtype=np.int64); validation=np.asarray(samples[::32],dtype=np.int64)
source=(HERE/'parent.py').read_text();needle='        return cols\n\n    def _compress_columns(self):';assert source.count(needle)==1
manifest=json.loads((HERE/'manifest.json').read_text());cache={};trials=manifest['trials']

def run(indices,actions=(),validate=False):
    pairs=tuple(sorted(slots[i] for i in indices)); key=(pairs,tuple(actions))
    if key in cache:return cache[key]
    if time.monotonic()+70>=deadline or len(trials)>=80:return None
    number=len(trials); folder=HERE/('trial_%03d'%number);folder.mkdir(exist_ok=True)
    insert='        # Original frozen pre-compression (column, position) pairs.\n'
    insert+='        deletions = '+repr(pairs)+'\n'
    insert+='        for column, position in sorted(deletions, reverse=True):\n            cols[column].pop(position)\n'
    insert+='        # Local existing semantic observations, no post-build graph rewrite.\n'
    insert+='        for column, node in '+repr(tuple(actions))+':\n            assert node < len(self.nodes)\n            cols[column].append(node)\n'
    path=folder/'candidate.py';path.write_text(source.replace(needle,insert+needle))
    spec=importlib.util.spec_from_file_location('candidate_trial_'+str(number),path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    circuit=module.build_circuit();cost=circuit.gatecost().total
    def metric(workload):
        raw=circuit.simulate_many(workload.tolist())
        return evaluator._tap2_metrics(raw,*workload.T)
    screen_result=metric(screen)
    result={'deletions':pairs,'observations':list(actions),'source':str(path),'cost':cost,
        'partial_product_count':circuit.partial_product_count,'screen_evm_db':screen_result['evm_db'],
        'screen_mae':screen_result['mae']}
    if validate and result['screen_evm_db'] < -57.51 and time.monotonic()+65<deadline:
        result['validation_evm_db']=metric(validation)['evm_db']
        if result['validation_evm_db'] < -57.53 and time.monotonic()+55<deadline:
            import subprocess
            process=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=max(5,int(deadline-time.monotonic()-12)))
            if process.returncode==0:
                result['complete_metrics']=json.loads(process.stdout)
                result['objectives']=[cost,result['complete_metrics']['evm_db'],circuit.partial_product_count]
            else:result['evaluation_error']=process.stderr
    trials.append(result);cache[key]=result
    state['trial_count']=len(trials)
    (HERE/'search_state.json').write_text(json.dumps(state,indent=2)+'\n')
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('trial',number,'removed',pairs,'actions',actions,'cost',cost,'screen',round(result['screen_evm_db'],4),'full',result.get('objectives'),flush=True)
    return result

if __name__=='__main__':
    ranked=[]
    for i in range(len(slots)):
        if time.monotonic()+100>=deadline:break
        rec=run((i,))
        if rec:ranked.append((rec['screen_evm_db'],i))
    ranked.sort();print('best singles:',[(round(x,4),slots[i]) for x,i in ranked[:20]],flush=True)
    for _,i in ranked[:min(9,len(ranked))]:
        if time.monotonic()+80>=deadline:break
        rec=cache.get(((slots[i],),()))
        if rec and rec['screen_evm_db']<-57.53:run((i,),validate=True) # cache precludes repeat; explicit below
    best=[i for _,i in ranked[:15]]
    current=[]
    while len(current)<min(12,len(best)) and time.monotonic()+100<deadline and len(trials)<77:
        next_set=[]
        for i in best:
            if i in current:continue
            rec=run(tuple(current+[i]))
            if rec:next_set.append((rec['screen_evm_db'],i,rec))
            if len(trials)>=77 or time.monotonic()+90>=deadline:break
        if not next_set:break
        _,i,rec=min(next_set);current.append(i)
        print('greedy',len(current),rec['screen_evm_db'],rec['deletions'],flush=True)
        if len(current)>=4 and rec['screen_evm_db']>-57.4:break
    # Full verify promising completed screen configurations, using no new trial source.
    for rec in sorted(trials,key=lambda r:r['screen_evm_db']):
        if time.monotonic()+85>=deadline:break
        if rec.get('complete_metrics') or rec['screen_evm_db']>=-57.51:continue
        path=Path(rec['source'])
        spec=importlib.util.spec_from_file_location('finalist_'+str(len(trials)),path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        circ=module.build_circuit();raw=circ.simulate_many(validation.tolist())
        rec['validation_evm_db']=evaluator._tap2_metrics(raw,*validation.T)['evm_db']
        if rec['validation_evm_db'] < -57.53 and time.monotonic()+60<deadline:
            import subprocess
            process=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=max(5,int(deadline-time.monotonic()-15)))
            if process.returncode==0:
                rec['complete_metrics']=json.loads(process.stdout)
                rec['objectives']=[rec['cost'],rec['complete_metrics']['evm_db'],rec['partial_product_count']]
                print('full verified',rec['deletions'],rec['objectives'],flush=True)
            else:rec['evaluation_error']=process.stderr
        (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    manifest['scan_finished_at']=time.monotonic()
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
