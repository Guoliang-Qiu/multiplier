"""Use remaining three configurations to prioritize exact constant consolidation."""
import importlib.util,json,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'open_question_solver'))
import eval as evaluator
state=json.loads((HERE/'search_state.json').read_text());manifest=json.loads((HERE/'manifest.json').read_text())
source=(HERE/'parent.py').read_text();needle='        return cols\n\n    def _compress_columns(self):';assert source.count(needle)==1
workload=np.load(ROOT/'stimulus.npy',mmap_mode='r');screen=np.asarray(workload[::128],dtype=np.int64);validation=np.asarray(workload[::32],dtype=np.int64)
# The parent has a one at column 4 and another at column 10, so deleting
# both and inserting ONE at column 4 + ONE at column 10 is exact but not useful.
# More useful: remove parent ONE at 4, insert two copies at column 3 (2*8=16).
# Column 3 is exact carry-only, so compare the actual full circuit.
plans=[(((4,6),),((3,1),(3,1))),
       (((4,6),(10,10)),((3,1),(3,1),(9,1),(9,1))),
       (((10,10),),((9,1),(9,1)))]
for removed,additions in plans:
 if len(manifest['trials'])>=80 or time.monotonic()+85>=state['deadline']:break
 i=len(manifest['trials']);directory=HERE/('trial_%03d'%i);directory.mkdir(exist_ok=True)
 insert='        # Original constant slots, removed in reverse order.\n'
 insert+='        for column, position in sorted('+repr(removed)+', reverse=True):\n            cols[column].pop(position)\n'
 insert+='        # Explicit constant compensation before compression (weighted split).\n'
 insert+='        for column, ignored_one in '+repr(additions)+':\n            cols[column].append(one)\n'
 path=directory/'candidate.py';path.write_text(source.replace(needle,insert+needle))
 spec=importlib.util.spec_from_file_location('constant_trial_'+str(i),path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 circuit=module.build_circuit(); cost=circuit.gatecost().total;raw=circuit.simulate_many(screen.tolist());s=evaluator._tap2_metrics(raw,*screen.T)
 rec={'deletions':removed,'observations':additions,'source':str(path),'cost':cost,'partial_product_count':circuit.partial_product_count,'screen_evm_db':s['evm_db']}
 raw=circuit.simulate_many(validation.tolist());rec['validation_evm_db']=evaluator._tap2_metrics(raw,*validation.T)['evm_db']
 if time.monotonic()+55<state['deadline']:
  import subprocess
  process=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=max(5,int(state['deadline']-time.monotonic()-15)))
  if process.returncode==0:
   rec['complete_metrics']=json.loads(process.stdout);rec['objectives']=[cost,rec['complete_metrics']['evm_db'],circuit.partial_product_count]
  else:rec['evaluation_error']=process.stderr
 manifest['trials'].append(rec);state['trial_count']=len(manifest['trials']);(HERE/'search_state.json').write_text(json.dumps(state,indent=2)+'\n');(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('constant split',i,rec,flush=True)
