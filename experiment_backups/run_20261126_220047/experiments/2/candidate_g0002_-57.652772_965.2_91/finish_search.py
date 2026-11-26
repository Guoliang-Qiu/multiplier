"""Final eight diverse candidate configurations within original 30-minute deadline."""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
HERE=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0006')
root=HERE.parents[2]
sys.path.insert(0,'/home/guoliang/open_question_solver')
manifest=json.loads((HERE/'manifest.json').read_text())
start=manifest['start_monotonic']; deadline=start+30*60
source=(HERE/'parent.py').read_text()
head,rest=source.split('    def _product_columns(self, a, b, c, d, zero, one):',1)
_,tail=rest.split('\ndef build_circuit():',1)
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit
samples=np.load(root/'stimulus.npy',mmap_mode='r')
xs=np.asarray(samples[::256],dtype=np.int64); xl=np.asarray(samples[::32],dtype=np.int64)
ref=lambda x:(x[:,0]*x[:,1]+x[:,2]*x[:,3]).astype(float)/128
# Deletes are in parent ORIGINAL pre-compression columns (prior to any wide mutation).
# Compiler applies every original position in descending order.
patterns=[([(4,0)],[]), ([(4,1)],[]), ([(4,0)],[(4,689,False)]),
 ([(4,1)],[(4,720,False)]), ([(5,6)],[]), ([(5,7)],[]),
 ([(4,0),(4,1)],[(4,689,False)]), ([(4,0),(4,1)],[(4,720,False)])]
for i,(drops,comp) in enumerate(patterns,start=72):
    if time.monotonic()+90>=deadline: break
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
      '        """Retain parent compensation and delete selected original slots."""',
      '        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)',
      '        del columns[4][4]', '        del columns[4][3]', '        del columns[4][2]',
      '        columns[4].append(self._not(230))','        columns[5].append(230)']
    for col,pos in sorted(drops,reverse=True): lines.append(f'        del columns[{col}][{pos}]')
    for col,node,neg in comp:lines.append(f'        columns[{col}].append({"self._not("+str(node)+")" if neg else node})')
    lines+=['        return columns']
    directory=HERE/'trials'/f'{i:03d}';directory.mkdir(parents=True,exist_ok=True)
    file=directory/'candidate.py';file.write_text(head+'\n'.join(lines)+'\n\ndef build_circuit():'+tail)
    spec=importlib.util.spec_from_file_location('trial_more_'+str(i),file)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    record={'index':i,'deletions':drops,'observations':[{'column':col,'node':node,'invert':neg} for col,node,neg in comp], 'proxy':'direct rounded-output subset'}
    try:
        c=module.build_circuit();c.validate()
        record['cost']=c.gatecost().total;record['partial_product_count']=c.partial_product_count
        output=np.asarray(c.simulate_many(xs.tolist()),dtype=float)
        record['screen_mse']=float(np.mean((ref(xs)-np.floor(output/128+.5))**2))
        if record['screen_mse'] < .107:
            output=np.asarray(c.simulate_many(xl.tolist()),dtype=float)
            record['validation_mse']=float(np.mean((ref(xl)-np.floor(output/128+.5))**2))
            record['status']='validated'
        else:record['status']='screen_rejected'
    except Exception as exc:record['status']='error';record['exception']=repr(exc)
    manifest['trials'].append(record)
    (directory/'metrics.json').write_text(json.dumps(record,indent=2))
    print(i,record,flush=True)
manifest['elapsed_seconds']=time.monotonic()-start
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
