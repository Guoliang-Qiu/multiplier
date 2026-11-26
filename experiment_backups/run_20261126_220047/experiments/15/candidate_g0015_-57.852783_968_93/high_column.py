"""Eight additional high-weight-signal-deletion trials; original deadline shared."""
import importlib.util,json,time,os,subprocess,sys
from pathlib import Path
import numpy as np
R=Path('/home/guoliang/multiplier'); E=R/'experiments/15/candidate_g0015_0006'
m=json.loads((E/'manifest.json').read_text()); deadline=m['deadline']; parent=(E/'parent.py').read_text()
s=importlib.util.spec_from_file_location('original', E/'parent.py'); mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod)
class Obs(mod.Candidate):
 def _compress_columns(self):
  self.original=[x[:] for x in self._columns];super()._compress_columns()
c=Obs()._build_circuit();stim=np.load(R/'stimulus.npy',mmap_mode='r')
selected=[(10,i) for i in (3,4,8,9,2,7,0,5)]
for k,(col,pos) in enumerate(selected):
 if len(m['trials'])>=80 or time.monotonic()+55>=deadline:break
 td=E/'trials'/f'{len(m["trials"]):03d}';td.mkdir(parents=True,exist_ok=True)
 path=td/'candidate.py';path.write_text(parent.replace('        return cols\n\n    def _compress_columns(self):', f'        # Remove original ({col}, {pos}) before compression.\n        del cols[{col}][{pos}]\n        return cols\n\n    def _compress_columns(self):'))
 spec=importlib.util.spec_from_file_location('trial_high_'+str(k),path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 circ=module.build_circuit();circ.validate();data=np.asarray(stim[::max(1,len(stim)//16384)][:16384]);raw=np.asarray(circ.simulate_many(data.tolist()),dtype=np.float64)
 exact=(data[:,0]*data[:,1]+data[:,2]*data[:,3])/128.; evm=float(20*np.log10(np.linalg.norm(exact-np.floor(raw/128.+.5))/np.linalg.norm(exact)))
 record={'trial':len(m['trials']),'deletions':[[col,pos]],'compensation':[],'observations':[],'seed':150006,'source':str(path),'proxy':'high-column signal screening','gate_cost':circ.gatecost().total,'partial_product_count':circ.partial_product_count,'validation_evm_db':evm}
 if evm< -57.53 and time.monotonic()+55<deadline:
  env={**os.environ,'PYTHONPATH':'/home/guoliang/open_question_solver'}
  g=subprocess.run([sys.executable,str(R/'gate_cost.py'),str(path)],env=env,capture_output=True,text=True,check=True,timeout=15)
  e=subprocess.run([sys.executable,str(R/'eval.py'),str(path),'--stimulus-file',str(R/'stimulus.npy')],env=env,capture_output=True,text=True,check=True,timeout=55)
  record['complete_gate_cost']=json.loads(g.stdout); record['complete_eval']=json.loads(e.stdout)
  obj=(record['complete_gate_cost']['gate_cost'],record['complete_eval']['evm_db'],record['complete_gate_cost']['partial_product_count'])
  record['objectives']=obj
  record['eligible']=obj[1]<-57.6 and not any(all(a<=b+1e-9 for a,b in zip(other,obj)) and any(a<b-1e-9 for a,b in zip(other,obj)) for other in m['archive_objectives'])
  m['finalists'].append(record)
 m['trials'].append(record);(E/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
 print('trial',record['trial'],(col,pos),'cost',record['gate_cost'],'validation',evm,'full',record.get('objectives'),'eligible',record.get('eligible'),flush=True)
m['search_finished_monotonic']=time.monotonic();(E/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
