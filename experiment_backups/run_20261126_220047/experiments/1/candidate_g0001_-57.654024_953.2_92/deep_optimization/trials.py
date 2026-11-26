"""Source-level motif trials for the assigned multiplier, never graph rewriting."""
from pathlib import Path
import json, subprocess, sys, os
ROOT=Path('/home/guoliang/multiplier')
HERE=ROOT/'experiments/1/candidate_g0001_0000/deep_optimization'
HERE.mkdir(parents=True,exist_ok=True)
base=(ROOT/'generations/1/candidate_g0001_0000.py').read_text()
old='''    def _gate(self, kind, *inputs, absorption=False):
        return super()._gate(kind, *inputs, absorption=absorption or self._USE_ABSORPTION)
'''
factor='''    def _gate(self, kind, *inputs, absorption=False):
        # Local distributivity before construction: share a common selector
        # across two Booth product terms; never rewrite a completed DAG.
        if kind in ('OR', 'AND') and len(inputs) == 2:
            outer, inner = kind, ('AND' if kind == 'OR' else 'OR')
            left, right = (self.nodes[x] for x in inputs)
            if left.kind == inner and right.kind == inner:
                common = set(left.inputs) & set(right.inputs)
                if common:
                    shared = next(iter(common))
                    x = next(i for i in left.inputs if i != shared)
                    y = next(i for i in right.inputs if i != shared)
                    return super()._gate(inner, shared, super()._gate(outer, x, y, absorption=True), absorption=True)
        return super()._gate(kind, *inputs, absorption=absorption or self._USE_ABSORPTION)
'''
assert base.count(old)==1
for name,src in [('factor',base.replace(old,factor)),('baseline',base)]:
    path=HERE/(name+'.py');path.write_text(src)
    env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
    commands=[['python',str(ROOT/'gate_cost.py'),str(path)],['python',str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')]]
    for cmd in commands:
        p=subprocess.run(cmd,env=env,text=True,capture_output=True)
        print(name,cmd[1],p.returncode,p.stdout.strip(),p.stderr.strip(),flush=True)
        if p.returncode:raise RuntimeError(f'{name} failed')
