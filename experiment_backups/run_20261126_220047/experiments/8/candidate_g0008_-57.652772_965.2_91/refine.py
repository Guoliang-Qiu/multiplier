"""Targeted deterministic beam of sixteen low-weight correction configurations."""
import json
import time
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import search as s


def main():
    state=s.budget();s.DEADLINE=state['deadline']; manifest=json.loads((s.HERE/'manifest.json').read_text())
    module=s.load(s.PARENT);pre=module.Candidate();cols=pre._product_columns(*pre.setup())
    data=np.asarray(np.load(s.STIMULUS,mmap_mode='r')[::1024][:1026]);vals=s.prefix_values(pre,data)
    parent=module.build_circuit();raw=np.asarray(parent.simulate_many([tuple(map(int,r)) for r in data]))
    a,b,c,d=data.T;reference=(a*b+c*d)/128
    configurations=[]
    for col in (4,5,6):
        for i in range(len(cols[col])):
            for j in range(i+1,len(cols[col])):
                if pre.nodes[cols[col][i]].kind=='ONE' or pre.nodes[cols[col][j]].kind=='ONE':continue
                deletion=((col,i),(col,j))
                for op in ('OR','AND','XOR'):
                    adds=((col,(op,(col,i),(col,j))),)
                    proxy,details=s.score_proxy(deletion,adds,cols,vals,raw,reference)
                    configurations.append((proxy,deletion,adds,details))
    for col in (4,5):
        for i in range(len(cols[col])):
            deletion=((col,i),)
            for adds in ((),((col,('ONE',)),),((col+1,('ONE',)),)):
                proxy,details=s.score_proxy(deletion,adds,cols,vals,raw,reference)
                configurations.append((proxy,deletion,adds,details))
    configurations.sort(key=lambda x:x[0]); seen=set();chosen=[]
    for item in configurations:
        signature=(item[1],item[2]);
        if signature in seen:continue
        if item[1] in seen and len(chosen)>8:continue
        seen.add(signature);seen.add(item[1]);chosen.append(item)
        if len(chosen)>=16:break
    archive=manifest['archive_objectives'];best=None
    for item in chosen:
        if not s.available(65):break
        i=len(manifest['trials']);proxy,deletion,adds,details=item
        directory=s.HERE/f'trial_{i:03d}';directory.mkdir(exist_ok=True)
        source=directory/'candidate.py';source.write_text(s.render(deletion,adds))
        circuit=s.load(source).build_circuit();cost=circuit.gatecost().total;count=circuit.partial_product_count
        small=s.metrics(circuit,data)
        record={'trial':i,'deletions':deletion,'compensation':adds,'observations':sorted({p for _,expr in adds for p in expr[1:] if isinstance(p,tuple)}),
                'seed':s.SEED,'proxy':details,'gate_cost':cost,'partial_product_count':count,'broad_evm_db':small['evm_db']}
        if small['evm_db'] < -57.30 and (cost<965.2 or count<91) and s.available(50):
            validation=np.asarray(np.load(s.STIMULUS,mmap_mode='r')[::128][:8208]);large=s.metrics(circuit,validation)
            record['validation_evm_db']=large['evm_db']
            if large['evm_db'] < -57.55 and s.available(45):
                import subprocess
                completed=subprocess.run([sys.executable,str(s.ROOT/'eval.py'),str(source),'--stimulus-file',str(s.STIMULUS)],capture_output=True,text=True,timeout=42,check=True)
                record['complete']=json.loads(completed.stdout)
                if s.objective_ok(cost,record['complete']['evm_db'],count,archive):
                    best={'objectives':[cost,record['complete']['evm_db'],count],'source':str(source)}
        (directory/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
        manifest['trials'].append(record)
        if best: manifest['best']=best
        (s.HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(i,deletion,adds,'cost',cost,'broad',small['evm_db'],'full',record.get('complete',{}).get('evm_db'),flush=True)
    print('TARGET_DONE',best)

if __name__=='__main__':main()
