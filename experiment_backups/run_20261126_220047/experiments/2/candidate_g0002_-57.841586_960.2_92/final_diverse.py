"""Six final diverse high-column trials within the 80-configuration cap."""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/2/candidate_g0002_0000'
sys.path.insert(0,'/home/guoliang/open_question_solver')
parent=HERE/'parent.py'; source=parent.read_text(); manifest=json.loads((HERE/'search_manifest.json').read_text())
needle=source[source.index('    def _product_columns(self, a, b, c, d, zero, one):'):source.index('\ndef build_circuit():')]
spec=importlib.util.spec_from_file_location('parent_final',parent); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
probe=m.Candidate(); a,b,c,d,z,o=probe.setup(); cols=probe._product_columns_before_compensation(a,b,c,d,z,o)
data=np.load(ROOT/'stimulus.npy',allow_pickle=False); cases=data[::32][:32768]
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
samples=cases[:1024].tolist(); freq={}
for st in range(0,len(samples),64):
    chunk=samples[st:st+64]; vals=_simulate_packed_values(probe,chunk,input_width=9)
    for col in range(5,11):
        for pos,node in enumerate(cols[col]):freq[col,pos]=freq.get((col,pos),0)+vals[node].bit_count()
rank=sorted(freq,key=lambda x:(freq[x]/len(samples)*(2**x[0]),x))
# A singleton high column, sparse cross-column, and bias-ranked low occurrences.
choices=[(rank[i],) for i in range(3)]+[tuple(rank[:2]),tuple(rank[:3]),tuple(sorted(rank[:4]))]
ref=(cases[:,0].astype(float)*cases[:,1]+cases[:,2]*cases[:,3])/128
for idx,ds in enumerate(choices):
    deletions=sorted(set(ds)|{(4,1)},reverse=True)
    body=['    def _product_columns(self, a, b, c, d, zero, one):','        """Remove low-activity weighted slots prior to the original compression."""','        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    body += [f'        del columns[{col}][{pos}]' for col,pos in deletions]
    body += ["        compensation = self._gate('OR', 119, 110)","        columns[4].append(self.add('OR', compensation, zero))",'        return columns']
    path=HERE/'trials'/f'final_diverse_{idx}.py';path.write_text(source.replace(needle,'\n'.join(body)+'\n'))
    sp=importlib.util.spec_from_file_location('final_diverse',path);mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
    circ=mod.build_circuit();raw=np.array(circ.simulate_many(cases.tolist()),dtype=float)
    mse=float(np.mean((ref-np.floor(raw/128+.5))**2))
    rec={'deletions':[list(x) for x in ds],'observations':[],'compensation':[],'proxy':float(sum(freq[x]/len(samples)*(2**x[0]) for x in ds)),'validation_mse':mse,'gate_cost':circ.gatecost().total,'partial_product_count':circ.partial_product_count,'path':str(path)}
    manifest['trials'].append(rec)
    print('diverse',idx,ds,rec['gate_cost'],rec['partial_product_count'],mse,flush=True)
manifest['final_diverse_time_monotonic']=time.monotonic()
(HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
