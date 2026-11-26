"""Deterministic wide partial-product search using the persisted monotonic deadline."""
import importlib.util, json, pathlib, random, time
import numpy as np
R=pathlib.Path('/home/guoliang/multiplier'); H=R/'experiments/13/candidate_g0013_0002'
D=json.loads((H/'deadline.json').read_text())['deadline_monotonic']; seed=130002; rng=random.Random(seed)
spec=importlib.util.spec_from_file_location('parent',H/'parent.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Trial(m.Candidate):
    deleted=(); compensation=()
    def _product_columns(self,a,b,c,d,zero,one):
        columns=super()._product_columns(a,b,c,d,zero,one)
        observations={(k,j):columns[k][j] for k in range(4,11) for j in range(len(columns[k]))}
        for k,j in sorted(self.deleted,reverse=True):del columns[k][j]
        for k,key in self.compensation: columns[k].append(one if key=='one' else observations[key])
        return columns
p=m.Candidate();a,b,c,d,z,o=p.setup(); columns=p._product_columns(a,b,c,d,z,o)
slots=[(k,j) for k in range(4,11) for j,n in enumerate(columns[k]) if n!=o]
workload=np.load(R/'stimulus.npy',mmap_mode='r'); small=np.asarray(workload[::256],dtype=np.int64); large=np.asarray(workload[::32],dtype=np.int64)
def observe(rows):
    v=np.zeros((len(p.nodes),len(rows)),dtype=np.uint8);v[o]=1
    for j,n in enumerate(p.input_ids):v[n]=(rows[:,j//9]>>(j%9))&1
    for j,node in enumerate(p.nodes):
        t=node.inputs
        if node.kind=='NOT':v[j]=1-v[t[0]]
        elif node.kind=='AND':v[j]=v[t[0]]&v[t[1]]
        elif node.kind=='OR':v[j]=v[t[0]]|v[t[1]]
        elif node.kind=='XOR':v[j]=v[t[0]]^v[t[1]]
        elif node.kind=='MUX_XOR':v[j]=v[t[4]]^((v[t[0]]&v[t[1]])|(v[t[2]]&v[t[3]]))
    return v
v=observe(small); weights={s:(v[columns[s[0]][s[1]]].astype(np.int64)<<s[0]) for s in slots}
base=m.build_circuit(); raw=np.array(base.simulate_many(small.tolist()),dtype=np.int64)
reference=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
norm=np.linalg.norm(reference)
def proxy(deletion,comp):
    change=np.zeros(len(small),dtype=np.int64)
    for s in deletion:change-=weights[s]
    for k,key in comp:change+=(1<<k) if key=='one' else (v[columns[key[0]][key[1]]].astype(np.int64)<<k)
    e=reference-np.floor((raw+change)/128+.5)
    return np.mean(e*e)
def evm(circuit,rows):
    r=(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3])/128
    y=np.asarray(circuit.simulate_many(rows.tolist()))
    return float(20*np.log10(np.linalg.norm(r-np.floor(y/128+.5))/np.linalg.norm(r)))
archive=json.loads((R/'generations/pareto_archive/archive.json').read_text())
population=[record['objectives'] for record in archive['records']]
for path in (R/'generations').glob('*/candidate_*.json'):
    try:
        x=json.loads(path.read_text()).get('objectives')
        if x and len(x)==3:population.append(x)
    except (ValueError,OSError):pass
manifest={'seed':seed,'start_monotonic':D-1800,'deadline_monotonic':D,'parent':{'gate_cost':973.2,'evm_db':-57.852453944355204,'partial_product_count':92},'original_columns':{str(k):[(j,p.nodes[n].kind,n) for j,n in enumerate(columns[k])] for k in range(11)},'population_objectives':population,'trials':[]}
ranked=sorted(slots,key=lambda s:(np.mean(weights[s]),s)); candidates=[]
for width in (1,2,3,4,6,8,12,16,20,24):
    candidates.append(tuple(ranked[:width]))
    for col in range(5,11):candidates.append(tuple(s for s in slots if s[0] in range(col-2,col+1))[:width])
    candidates.append(tuple(slots[::max(1,len(slots)//width)][:width]))
    for _ in range(4):candidates.append(tuple(rng.sample(slots,min(width,len(slots)))))
for n in set(columns[k][j] for k,j in slots):
    group=tuple(s for s in slots if columns[s[0]][s[1]]==n)
    if len(group)>1:candidates.append(group)
seen=set();number=0;best=None
for width in (1,2,3,4,6,8,12,16,20,24):
    if time.monotonic()>D-45 or number>=80:break
    proposals=[]
    for pattern in candidates:
        if time.monotonic()>D-45:break
        deletion=tuple(sorted(set(pattern)))
        if len(deletion)!=width or deletion in seen:continue
        seen.add(deletion)
        comp=[];initial=proxy(deletion,comp)
        # Coordinate-descent rounded-error compensation: retained semantic signals,
        # repeated or nonconsecutive weights, constant actions, shared observations.
        actions=[(k,'one') for k in range(4,11)]+[(k,s) for k in range(4,11) for s in slots if s not in deletion and s[0]>=6]
        for _ in range(min(8,max(1,width))):
            if time.monotonic()>D-45:break
            current=proxy(deletion,comp); improvement=None
            for act in actions:
                if time.monotonic()>D-45:break
                if act in comp:continue
                score=proxy(deletion,comp+[act])+.0001*(len(comp)+1)
                if score<current-.00002 and (improvement is None or score<improvement[0]): improvement=(score,act)
            if improvement is None:break
            comp.append(improvement[1])
        score=proxy(deletion,comp)+.0001*len(comp)-.00002*width
        proposals.append((score,deletion,tuple(comp),initial))
    proposals.sort()
    for score,deletion,comp,initial in proposals[:6]:
        if time.monotonic()>D-45 or number>=80:break
        number+=1;folder=H/f'trial_{number:03d}';folder.mkdir(exist_ok=True)
        Trial.deleted=deletion;Trial.compensation=comp
        try:
            circuit=Trial()._build_circuit();circuit.validate();cost=circuit.gatecost().total
            subset=evm(circuit,small)
            validation=evm(circuit,large) if subset < -57.35 and time.monotonic()<D-45 else None
            trial={'deletion_slots':deletion,'observations':[x[1] for x in comp if x[1]!='one'],'compensation':comp,'proxy':score,'uncompensated_proxy':initial,'subset_evm_db':subset,'validation_evm_db':validation,'gate_cost':cost,'partial_product_count':circuit.partial_product_count}
            if validation is not None and validation< -57.6 and cost<973.2 and circuit.partial_product_count<92:
                key=(validation+.004*(cost-973.2),cost,circuit.partial_product_count)
                if best is None or key<best[0]:best=(key,trial);manifest['best']=trial;(H/'shortlist.json').write_text(json.dumps(trial,indent=2)+'\n')
        except Exception as exc:trial={'deletion_slots':deletion,'compensation':comp,'error':repr(exc)}
        manifest['trials'].append(trial);(folder/'metrics.json').write_text(json.dumps(trial,indent=2)+'\n')
        (H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('width',width,'trials',number,'seconds left',round(D-time.monotonic()),'best',best[0] if best else None,flush=True)
manifest['stopped_monotonic']=time.monotonic();manifest['trial_count']=number
(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
