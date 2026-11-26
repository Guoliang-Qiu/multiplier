"""Continue the persisted 80-configuration cap with retained-slot observations."""
import json
import importlib.util
import sys
import subprocess
import os
import numpy as np
import search

HERE = search.HERE
manifest_path = HERE / 'manifest.json'
manifest = json.loads(manifest_path.read_text())
assert len(manifest['trials']) == 66
module = search.load_parent()
samples = np.load(search.STIMULUS).astype(np.int64)
signals, raw, target, columns, arrays = search.proxy_setup(samples[::256], module)
base = set(search.BASE_DELETED)
# Existing semantic partial-products can be reused in another slot without
# synthesizing a new observation cone. Explore shared-node replacements and
# changes of compressor ordering at the quantization boundary.
variants = []
for col in (4, 5, 6):
    for pos in range(len(columns[col])):
        slot = (col, pos)
        if slot in base: continue
        for obscol in (col, max(3, col - 1)):
            for obspos in range(len(columns[obscol])):
                obs = (obscol, obspos)
                if obs in base or obs == slot: continue
                correction = arrays[columns[obscol][obspos]].astype(np.int64) * (1 << col)
                score = search.proxy(base | {slot}, correction, signals, raw, target)
                variants.append((score, slot, obs, col))
variants.sort(key=lambda x: x[0])
selected = []
for v in variants:
    if v[1] not in [q[1] for q in selected]: selected.append(v)
    if len(selected) == 8: break
# Include exact same-node reorder and pure removal plus constant compensation.
for col, pos in ((4, 0), (4, 2), (4, 4), (5, 0), (5, 2), (5, 4)):
    selected.append((0., (col, pos), (col, pos), col))
print('additional', len(selected), 'remaining', search.remaining(), flush=True)
for score, slot, observation, col in selected:
    if not search.check(100) or len(manifest['trials']) >= 80: break
    number = len(manifest['trials'])
    directory = search.TRIALS / ('trial_%03d' % number)
    directory.mkdir(exist_ok=True)
    source = directory / 'candidate.py'
    text = search.source_for(base | {slot}, [])
    original = '        for col, pos in '
    assert original in text
    text = text.replace(original,
        '        # Retained pre-compression semantic observation; shared cone.\n'
        '        observed = columns[%d][%d]\n' % observation + original, 1)
    text = text.replace('        return columns\n',
                        '        columns[%d].append(observed)\n        return columns\n' % col, 1)
    source.write_text(text)
    entry = {'id':number,'deleted':sorted(base|{slot}),'observation':observation,
             'compensation':[[col,'retained original observation']], 'proxy':score,
             'source':str(source)}
    try:
        spec=importlib.util.spec_from_file_location('retained_%d'%number,source)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        circuit=mod.build_circuit();circuit.validate()
        entry['cost']=circuit.gatecost().total
        entry['slots']=circuit.partial_product_count
        for stride, label in ((256,'screen'),(32,'validation')):
            data=samples[::stride]
            result=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.int64)
            reference=data[:,0]*data[:,1]+data[:,2]*data[:,3]
            err=reference/128-np.floor(result/128+.5)
            entry[label+'_mse']=float(np.mean(err*err))
            if label=='screen' and entry[label+'_mse'] > .110: break
        if entry.get('validation_mse',1) <= .105 and search.check(100):
            env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=str(search.ROOT.parent/'open_question_solver'))
            tool=subprocess.run([sys.executable,str(search.ROOT/'gate_cost.py'),str(source)],capture_output=True,text=True,check=True,timeout=15,env=env)
            entry['gate_cost_tool']=json.loads(tool.stdout)
            ev=subprocess.run([sys.executable,str(search.ROOT/'eval.py'),str(source),'--stimulus-file',str(search.STIMULUS)],capture_output=True,text=True,check=True,timeout=min(80,max(10,search.remaining()-55)),env=env)
            entry['evaluation']=json.loads(ev.stdout)
            entry['objectives']=[entry['cost'],entry['evaluation']['evm_db'],entry['slots']]
            population=[r['objectives'] for r in json.loads((search.ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
            for generation in (10,11):
                for path in (search.ROOT/'generations'/str(generation)).glob('candidate*.json'):
                    meta=json.loads(path.read_text())
                    if 'objectives' in meta: population.append(meta['objectives'])
            entry['nondominated']=entry['evaluation']['evm_db'] < -57.6 and not any(all(p[i]<=entry['objectives'][i] for i in range(3)) for p in population)
            if entry['nondominated'] and (not manifest.get('best') or entry['cost'] < manifest['best']['cost']):
                manifest['best']={'source':str(source),'cost':entry['cost'],'slots':entry['slots'],'evm_db':entry['evaluation']['evm_db'],'id':number}
            print('FULL',number,entry['objectives'],entry['nondominated'],flush=True)
    except Exception as exc:
        entry['error']=repr(exc);print('ERROR',number,repr(exc),flush=True)
    manifest['trials'].append(entry)
    (directory/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('trial',number,'mse',entry.get('screen_mse'),'cost',entry.get('cost'),'remaining',search.remaining(),flush=True)
manifest['remaining_at_stop']=search.remaining()
manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
