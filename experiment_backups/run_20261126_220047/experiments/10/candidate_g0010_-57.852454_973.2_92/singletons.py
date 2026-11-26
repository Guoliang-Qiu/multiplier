"""Follow-up deterministic high-column singleton screening (shares persisted deadline)."""
import pathlib, json, time, importlib.util, numpy as np, subprocess, sys
ROOT=pathlib.Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/10/candidate_g0010_0004'
text=(HERE/'search.py').read_text().split('# Seeded diverse greedy expansion')[0].replace('save()\n\ndef predicted','\n\ndef predicted')
exec(compile(text,str(HERE/'search.py'),'exec'))
# Preserve completed first-run manifest, rather than reset it from imported setup.
manifest=json.loads((HERE/'manifest.json').read_text())
choices=sorted((p for p in slots if p[0]>=8), key=lambda p:(predicted([p],[])[0],-p[0],p[1]))[:20]
for p in choices:
    if len(manifest['trials'])>=80 or time.monotonic()>DEADLINE-110:break
    idx=len(manifest['trials']);path=HERE/('trial_%03d'%idx);path.mkdir(exist_ok=True)
    src=path/'candidate.py';src.write_text(render([p],[]))
    rec={'index':idx,'deletions':[list(p)],'compensation':[],'observations':[],'proxy_mse':predicted([p],[])[0],'source':str(src)}
    try:
        spec=importlib.util.spec_from_file_location('singleton_%d'%idx,src);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        circuit=m.build_circuit();rec['cost']=circuit.gatecost().total;rec['slots']=circuit.partial_product_count
        result=np.asarray(circuit.simulate_many(subset.tolist()),dtype=np.int64)
        rec['screen_mse']=float(np.mean((ref-((result+64)//128)*128).astype(float)**2))
        if rec['screen_mse']<1800 and time.monotonic()<DEADLINE-90:
            rv=np.asarray(circuit.simulate_many(validation.tolist()),dtype=np.int64)
            vref=validation[:,0]*validation[:,1]+validation[:,2]*validation[:,3]
            rec['validation_mse']=float(np.mean((vref-((rv+64)//128)*128).astype(float)**2))
            if rec['validation_mse']<1800 and not dominated([rec['cost'],-57.6,rec['slots']]) and time.monotonic()<DEADLINE-85:
                gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(src)],capture_output=True,text=True,timeout=15,check=True)
                ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(src),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=65,check=True)
                rec['full_cost']=json.loads(gc.stdout);rec['full_eval']=json.loads(ev.stdout)
                manifest['finalists'].append(idx)
    except Exception as exc:rec['failure']=repr(exc)
    manifest['trials'].append(rec);save()
    print('trial',idx,'slot',p,'mse',rec.get('screen_mse'),'full',rec.get('full_eval',{}).get('evm_db'),flush=True)
manifest['search_finished_monotonic']=time.monotonic();save()
