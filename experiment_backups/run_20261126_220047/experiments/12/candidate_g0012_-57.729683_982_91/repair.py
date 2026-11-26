"""Repair and evaluate the fourteen already-counted retained-signal trials."""
import json
import importlib.util
import subprocess
import sys
import os
import numpy as np
import search
sys.path.insert(0, str(search.ROOT.parent/'open_question_solver'))

manifest_path=search.HERE/'manifest.json'
m=json.loads(manifest_path.read_text())
samples=np.load(search.STIMULUS).astype(np.int64)
archive=json.loads((search.ROOT/'generations/pareto_archive/archive.json').read_text())
population=[r['objectives'] for r in archive['records']]
for generation in (10,11):
    for path in (search.ROOT/'generations'/str(generation)).glob('candidate*.json'):
        meta=json.loads(path.read_text())
        if 'objectives' in meta: population.append(meta['objectives'])
for entry in m['trials'][66:80]:
    if not search.check(100): break
    source=search.TRIALS/('trial_%03d'%entry['id'])/'candidate.py'
    text=source.read_text()
    col=entry['compensation'][0][0]
    assert '        columns[%d].append(observed)\n        return columns\n'%col in text
    entry.pop('error',None)
    try:
        spec=importlib.util.spec_from_file_location('fixed_%d'%entry['id'],source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        circuit=module.build_circuit();circuit.validate()
        entry['cost']=circuit.gatecost().total
        entry['slots']=circuit.partial_product_count
        for stride,label in ((256,'screen'),(32,'validation')):
            data=samples[::stride]
            result=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.int64)
            reference=data[:,0]*data[:,1]+data[:,2]*data[:,3]
            err=reference/128-np.floor(result/128+.5)
            entry[label+'_mse']=float(np.mean(err*err))
            if label=='screen' and entry[label+'_mse']>.110: break
        if entry.get('validation_mse',1)<=.105 and search.check(100):
            env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=str(search.ROOT.parent/'open_question_solver'))
            tool=subprocess.run([sys.executable,str(search.ROOT/'gate_cost.py'),str(source)],capture_output=True,text=True,check=True,timeout=15,env=env)
            entry['gate_cost_tool']=json.loads(tool.stdout)
            ev=subprocess.run([sys.executable,str(search.ROOT/'eval.py'),str(source),'--stimulus-file',str(search.STIMULUS)],capture_output=True,text=True,check=True,timeout=min(80,max(10,search.remaining()-55)),env=env)
            entry['evaluation']=json.loads(ev.stdout)
            entry['objectives']=[entry['cost'],entry['evaluation']['evm_db'],entry['slots']]
            entry['nondominated']=entry['evaluation']['evm_db'] < -57.6 and not any(all(p[i]<=entry['objectives'][i] for i in range(3)) for p in population)
            if entry['nondominated'] and (not m.get('best') or entry['cost']<m['best']['cost']):
                m['best']={'source':str(source),'cost':entry['cost'],'slots':entry['slots'],'evm_db':entry['evaluation']['evm_db'],'id':entry['id']}
            print('FULL',entry['id'],entry['objectives'],entry['nondominated'],flush=True)
    except Exception as exc:
        entry['error']=repr(exc)
        print('ERROR',entry['id'],repr(exc),flush=True)
    directory=source.parent
    (directory/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
    manifest_path.write_text(json.dumps(m,indent=2)+'\n')
    print('trial',entry['id'],'mse',entry.get('screen_mse'),'cost',entry.get('cost'),'remaining',search.remaining(),flush=True)
m['remaining_at_stop']=search.remaining()
manifest_path.write_text(json.dumps(m,indent=2)+'\n')
