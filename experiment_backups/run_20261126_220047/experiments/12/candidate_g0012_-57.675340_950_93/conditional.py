"""Use remaining four trial slots for local semantic-signal compensation."""
import json
import sys
import numpy as np
import search

journal=json.loads(search.MANIFEST.read_text())
assert len(journal['trials']) == 76
samples=np.asarray(np.load(search.STIM,mmap_mode='r')[::257][:4096])
parent=search.module(search.PARENT,'conditional_parent')
original=parent.build_circuit()
raw_evm,raw=search.metric(original,samples)
cols,signals,shadow=search.semantic_slots(parent,samples)
ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(float)/128
choices=[]
for deleted in ((4,4),(4,1),(4,0),(4,2)):
    for col in range(4,11):
        for pos,node in enumerate(cols[col]):
            if (col,pos)==deleted or node in (shadow._zero,shadow._one): continue
            removed=signals[cols[deleted[0]][deleted[1]]].astype(np.int32)
            observed=signals[node].astype(np.int32)
            shifted=raw-16*removed+16*observed
            error=ref-np.floor(shifted/128+.5)
            mse=float(np.mean(error**2))
            similarity=float(np.mean(removed!=observed))
            choices.append((mse,similarity,deleted,(col,pos)))
choices.sort()
print('best semantic observations',choices[:20],flush=True)
selected=[]
for entry in choices:
    if entry[2] not in [v[2] for v in selected] or (entry[2]==(4,4) and sum(v[2]==(4,4) for v in selected)<3):
        selected.append(entry)
    if len(selected)==4:break
for mse,sim,deleted,observation in selected:
    if search.remaining()<90:break
    index=len(journal['trials'])
    folder=search.ROOT/f'trial_{index:03d}'
    folder.mkdir(exist_ok=True)
    source=folder/'candidate.py'
    code=search.describe_source([deleted],[(4,'observed')])
    marker='        del columns[4][1]\n'
    # Capture retained pre-compression node before existing parent removal.
    code=code.replace(marker,f'        observed = columns[{observation[0]}][{observation[1]}]\n'+marker,1)
    source.write_text(code)
    record={'id':index,'deletions':[deleted],'compensation':[[4,'observed']],
            'observations':[observation],'proxy_mse':mse,'similarity':sim,'source':str(source)}
    try:
        circuit=search.module(source,'conditional_trial_'+str(index)).build_circuit()
        circuit.validate()
        record['gate_cost']=circuit.gatecost().total
        record['partial_product_count']=circuit.partial_product_count
        record['screen_evm'],_=search.metric(circuit,samples)
        if record['screen_evm'] < -57.45:
            validation=np.asarray(np.load(search.STIM,mmap_mode='r')[::43][:24576])
            record['validation_evm'],_=search.metric(circuit,validation)
        if record.get('validation_evm',0)<-57.55 and search.remaining()>70:
            import subprocess
            cmd=[sys.executable,str(search.WORKSPACE/'eval.py'),str(source),'--stimulus-file',str(search.STIM)]
            process=subprocess.run(cmd,capture_output=True,text=True,timeout=min(65,max(1,search.remaining()-10)),cwd=search.WORKSPACE)
            if process.returncode:raise RuntimeError(process.stderr)
            record['full_eval']=json.loads(process.stdout)
            obj=(record['gate_cost'],record['full_eval']['evm_db'],record['partial_product_count'])
            if obj[1]<-57.6 and search.nondominated(obj,search.archive()):
                journal['selected']=index
    except Exception as exc:
        record['failure']=repr(exc)
    journal['trials'].append(record)
    search.MANIFEST.write_text(json.dumps(journal,indent=2)+'\n')
    print('trial',index,record,flush=True)
