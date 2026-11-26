"""Bounded deterministic wide partial-product search, using only fixed stimulus."""
import json, time, random, sys, pathlib, numpy as np
R=pathlib.Path('/home/guoliang/multiplier'); D=R/'experiments/13/candidate_g0013_0005'; sys.path.insert(0,str(R))
import gate_cost, eval as ev
state=json.loads((D/'deadline.json').read_text()); deadline=state['deadline']; rng=random.Random(state['seed'])
parent=(D/'parent.py').read_text(); begin=parent.index('    def _product_columns(self, a, b, c, d, zero, one):'); end=parent.index('\ndef build_circuit():',begin)
existing={(4,0),(4,2),(4,3)}
def source(group,comp):
    s='    def _product_columns(self, a, b, c, d, zero, one):\n        """Remove original weighted slots and insert explicit local bias compensation."""\n        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)\n        g_0, g_2 = columns[4][0], columns[4][3]\n'
    for col,pos in sorted(existing|set(group),reverse=True): s+=f'        del columns[{col}][{pos}]\n'
    s+='        columns[4].append(g_2)\n        columns[5].append(g_0)\n'
    for col,bit in comp:
        s+=f'        columns[{col}].append({bit})\n'
    return parent[:begin]+s+'        return columns\n'+parent[end:]
def signals(c,samples):
    v=[None]*len(c.nodes); n=len(samples)
    for i,node in enumerate(c.input_ids): v[node]=((samples[:,i//9]>>(i%9))&1).astype(np.int8)
    for i,node in enumerate(c.nodes):
        if v[i] is not None: continue
        a=node.inputs; k=node.kind
        if k=='ZERO':v[i]=np.zeros(n,dtype=np.int8)
        elif k=='ONE':v[i]=np.ones(n,dtype=np.int8)
        elif k=='NOT':v[i]=1-v[a[0]]
        elif k=='AND':v[i]=v[a[0]]&v[a[1]]
        elif k=='OR':v[i]=v[a[0]]|v[a[1]]
        elif k=='XOR':v[i]=v[a[0]]^v[a[1]]
        elif k=='MUX_XOR':v[i]=v[a[4]]^((v[a[0]]&v[a[1]])|(v[a[2]]&v[a[3]]))
        else:raise ValueError(k)
    return v
def subset(path,samples):
    c=gate_cost.load_module(path).build_circuit(); c.validate();v=signals(c,samples)
    raw=sum(v[node].astype(np.int64)*(1<<bit) for bit,node in enumerate(c.output_ids));raw=np.where(raw>=1<<18,raw-(1<<19),raw)
    ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128
    err=ref-np.floor(raw/128+0.5)
    return {'gate_cost':c.gatecost().total,'partial_product_count':c.partial_product_count,'evm_db':float(20*np.log10(np.sqrt(np.mean(err**2))/np.sqrt(np.mean(ref**2)))),'raw':raw}
def run():
    stimulus=np.load(R/'stimulus.npy',mmap_mode='r'); small=np.asarray(stimulus[::257],dtype=np.int64); medium=np.asarray(stimulus[::37],dtype=np.int64)
    c=gate_cost.load_module(D/'parent.py').Candidate();a,b,cc,d,z,o=c.setup();columns=c._product_columns_before_compensation(a,b,cc,d,z,o)
    originals={(col,pos):node for col,bucket in enumerate(columns[:11]) for pos,node in enumerate(bucket) if col>=4 and (col,pos) not in existing and node not in (z,o)}
    values=signals(c,small); contrib={k:values[node].astype(np.float64)*(1<<k[0]) for k,node in originals.items()}
    parent_small=subset(D/'parent.py',small); baseline=parent_small['raw']; ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
    ranked=sorted(originals,key=lambda k:(k[0]*5+np.mean(contrib[k])/16+np.std(contrib[k])/16,k[1])); population=[]
    for f in sorted((R/'generations').glob('*/summary.json')):
        try:population.extend(tuple(x['objectives']) for x in json.loads(f.read_text()).get('population',[]) if x.get('passed'))
        except (ValueError,KeyError):pass
    population.extend(tuple(x['objectives']) for x in json.loads((R/'generations/pareto_archive/archive.json').read_text())['records'])
    dominated=lambda m:any(all(x<=y+1e-8 for x,y in zip(p,(m['gate_cost'],m['evm_db'],m['partial_product_count']))) and any(x<y-1e-8 for x,y in zip(p,(m['gate_cost'],m['evm_db'],m['partial_product_count']))) for p in population)
    manifest={'start':state,'original_column_lengths':list(map(len,columns)),'parent':{'gate_cost':parent_small['gate_cost'],'partial_product_count':parent_small['partial_product_count'],'full_evm_db':json.loads((D/'parent_eval.json').read_text())['evm_db']},'population_size':len(population),'trials':[],'winner':None}
    (D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');groups=[]
    for size in (1,2,3,4,5,6,8,10,12,16,20,24):
        groups.append(tuple(ranked[:size]));groups.append(tuple(sorted(originals)[:size]))
        for _ in range(3):groups.append(tuple(rng.sample(ranked[:min(len(ranked),size*3+12)],size)))
    repeats={}
    for k,node in originals.items():repeats.setdefault(node,[]).append(k)
    groups=[tuple(x) for x in repeats.values() if len(x)>1]+groups
    seen=set(); survivors=[]
    for group in groups:
        if time.monotonic()>deadline-85 or len(manifest['trials'])>=80:break
        group=tuple(sorted(set(group)))
        if not group or group in seen:continue
        seen.add(group);removed=np.sum([contrib[k] for k in group],axis=0)
        # Rounded-output quantization crossing proxy; conditional observations are
        # retained input signals, rather than inferred don't-care conditions.
        action=[]
        for col in (4,5,6,7,8,9,10):
            action.append(());action.append(((col,'one'),))
            for col2 in range(col,11):action.append(((col,'one'),(col2,'one')))
        scores=[]
        for actions in action:
            correction=sum(1<<k for k,_ in actions)
            error=ref-np.floor((baseline-removed+correction)/128+0.5)
            scores.append((float(np.mean(error**2)+2e-6*np.var(removed-correction)+2e-5*len(actions)-1e-5*len(group)),actions))
        proxy,comp=min(scores,key=lambda x:x[0]);i=len(manifest['trials'])+1;tdir=D/f'trial_{i:03d}';tdir.mkdir(exist_ok=True);file=tdir/'candidate.py';file.write_text(source(group,comp))
        result=subset(file,small);result.pop('raw');record={'trial':i,'deletions':group,'observations':[],'compensation':comp,'seed':state['seed'],'proxy':proxy,'small':result,'source':str(file)}
        if result['evm_db']<-57.50 and not dominated(result):
            medium_result=subset(file,medium);medium_result.pop('raw');record['medium']=medium_result
            if medium_result['evm_db']<-57.59 and not dominated(medium_result):survivors.append(record)
        manifest['trials'].append(record);(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('trial',i,len(group),comp,result,'time',int(deadline-time.monotonic()),flush=True)
    survivors.sort(key=lambda x:(x['medium']['gate_cost']+4*x['medium']['partial_product_count']+120*max(0,x['medium']['evm_db']+57.8)))
    print('shortlist',len(survivors),flush=True)
    for record in survivors[:5]:
        if time.monotonic()>deadline-55:break
        module=gate_cost.load_module(pathlib.Path(record['source']));cost=gate_cost.evaluate(module);performance=ev.evaluate(module,R/'stimulus.npy')
        record['full']={**cost,'evm_db':performance['evm_db'],'performance':performance}
        if performance['evm_db']<-57.6 and not dominated(record['full']):
            incumbent=manifest['winner'];rank=lambda x:x['full']['gate_cost']+4*x['full']['partial_product_count']+120*max(0,x['full']['evm_db']+57.8)
            if incumbent is None or rank(record)<rank(incumbent):manifest['winner']=record
        (D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('FULL',record['trial'],record['full']['gate_cost'],performance['evm_db'],flush=True)
    manifest['search_end']=time.monotonic();(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':run()
