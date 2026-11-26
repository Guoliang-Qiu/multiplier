"""Verify restored parent, compare current population, deliver, then mark complete."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent.parent
SOURCE=ROOT/'parent.py'
TARGET=WORK/'generations/14/candidate_g0014_0004.py'
STIM=WORK/'stimulus.npy'
env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
def run(name,args):
    result=subprocess.run([sys.executable,str(WORK/name),str(SOURCE),*args],env=env,cwd=WORK,capture_output=True,text=True,check=True)
    return json.loads(result.stdout)
cost=run('gate_cost.py',[])
performance=run('eval.py',['--stimulus-file',str(STIM)])
assert performance['evm_db'] < -57.6
source=SOURCE.read_text()
for forbidden in ('def _optimize_boolean_graph','self.nodes =','self.input_ids =','self.output_ids = other','Circuit()'):
    assert forbidden not in source,forbidden
assert source==TARGET.read_text(),'Unexpected assigned candidate change during search'
obj=[cost['gate_cost'],performance['evm_db'],cost['partial_product_count']]
archive=json.loads((WORK/'generations/pareto_archive/archive.json').read_text())['records']
population=[{'path':r['candidate_path'],'objectives':r['objectives']} for r in archive]
for path in (WORK/'generations/14').glob('*.json'):
    try:
        row=json.loads(path.read_text());v=row.get('objectives')
        if v:population.append({'path':str(path),'objectives':v})
    except (ValueError,TypeError):pass
dominators=[p for p in population if all(x<=y+1e-9 for x,y in zip(p['objectives'],obj)) and any(x<y-1e-9 for x,y in zip(p['objectives'],obj))]
search=json.loads((ROOT/'compensated_manifest.json').read_text())
measured=json.loads((ROOT/'measured_manifest.json').read_text())
earlier=json.loads((ROOT/'manifest.json').read_text())
report={'result':'verified_parent_no_eligible_tradeoff','search_seed':140004,
        'start_monotonic':json.loads((ROOT/'search_clock.json').read_text())['start'],
        'deadline_monotonic':search['deadline'],'search_end_monotonic':search['end'],
        'heuristic_budget_seconds':1800,'configuration_count':search['total_trials'],
        'original_precompression_slots':92,'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'deletions':[[4,0],[4,2],[4,3]],'observations':[[4,0],[4,3]],
        'compensation':[{'source_original_slot':[4,3],'column':4},{'source_original_slot':[4,0],'column':5}],
        'full_gate_cost':cost,'full_evaluation':performance,'objectives':obj,
        'population_size':len(population),'population_dominators':dominators,
        'earlier_trials':len(earlier['trials']),'measured_trials':len(measured['trials']),
        'compensated_and_large_trials':len(search['trials']),
        'note':'Subset errors and arithmetic proxy are screening evidence, never formal equivalence or full EVM.'}
(ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
# Source copy occurs after verification; marker is written only after all child commands exit.
shutil.copyfile(SOURCE,TARGET)
assert hashlib.sha256(TARGET.read_bytes()).hexdigest()==report['source_sha256']
(ROOT/'partial_product.complete').write_text('complete\n')
print(json.dumps({'result':report['result'],'objectives':obj,'configurations':search['total_trials'],'population_dominators':len(dominators),'marker':str(ROOT/'partial_product.complete')}))
