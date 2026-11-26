"""Bounded construction-time cone variants of the immutable handoff."""
from pathlib import Path
import subprocess, json, os
ROOT=Path('/home/guoliang/multiplier')
BASE=ROOT/'experiments/4/candidate_g0004_0006/parent.py'
DEST=ROOT/'experiments/4/candidate_g0004_0006/deep_optimization'
DEST.mkdir(exist_ok=True)
source=BASE.read_text()
env=dict(os.environ, OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
old='carry = self._and(self._or(x, y), self._or(carry, xy))'
variants={
 'carry_sop': (old,'carry = self._or(xy, self._and(carry, self._or(x, y)))'),
 'carry_alt': (old,'carry = self._or(self._and(x, carry), self._and(y, self._or(x, carry)))'),
 'step4_sign_mux': ('val = self._or(self._and(one, mk), self._and(negative, self._not(mk)))', 'val = self._mux_xor(one, mk, negative, self._not(mk), zero)'),
 'compress5_last': ('x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)', 'x, y, z = (bucket.pop(), bucket.pop(), bucket.pop()) if col == 5 else (bucket.pop(0), bucket.pop(0), bucket.pop(0))'),
 'compress6_last': ('x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)', 'x, y, z = (bucket.pop(), bucket.pop(), bucket.pop()) if col == 6 else (bucket.pop(0), bucket.pop(0), bucket.pop(0))'),
 'compress7_last': ('x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)', 'x, y, z = (bucket.pop(), bucket.pop(), bucket.pop()) if col == 7 else (bucket.pop(0), bucket.pop(0), bucket.pop(0))'),
 'compress8_last': ('x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)', 'x, y, z = (bucket.pop(), bucket.pop(), bucket.pop()) if col == 8 else (bucket.pop(0), bucket.pop(0), bucket.pop(0))'),
}
rows=[]
for name,(before,after) in variants.items():
    assert source.count(before)==1,(name,source.count(before))
    trial=DEST/(name+'.py'); trial.write_text(source.replace(before,after))
    run=subprocess.run(['python','gate_cost.py',str(trial)],cwd=ROOT,env=env,capture_output=True,text=True)
    if run.returncode: raise RuntimeError((name,run.stderr))
    cost=json.loads(run.stdout); row={'trial':name,**cost}
    print(json.dumps(row),flush=True); rows.append(row)
(DEST/'cost_screen.json').write_text(json.dumps(rows,indent=2)+'\n')
