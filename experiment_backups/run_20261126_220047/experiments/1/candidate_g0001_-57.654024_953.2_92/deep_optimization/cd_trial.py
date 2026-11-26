"""Test archive XOR-to-OR CD correction on compatible merged CD cone."""
from pathlib import Path
import subprocess,os
root=Path('/home/guoliang/multiplier');here=root/'experiments/1/candidate_g0001_0000/deep_optimization'
source=(here/'factor.py').read_text()
old='''        # Original parent (column, position) = (4, 1); reverse-order removal.
        del columns[4][1]
        columns[4].append(one)
        return columns'''
new='''        # Preserve the source CD sum/carry pair by semantic signal, not node ID.
        # The OR correction is the verified archived col-4 XOR-to-OR motif.
        omitted = columns[4][3]
        carry_node = self.nodes[columns[5][-1]]
        assert self.nodes[omitted].kind == 'XOR' and carry_node.kind == 'AND'
        assert set(self.nodes[omitted].inputs) == set(carry_node.inputs)
        columns[4][3] = self._or(*carry_node.inputs)
        del columns[4][1]
        columns[4].append(one)
        return columns'''
assert source.count(old)==1
path=here/'factor_cd_or.py';path.write_text(source.replace(old,new))
env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
for command in (['python',str(root/'gate_cost.py'),str(path)],['python',str(root/'eval.py'),str(path),'--stimulus-file',str(root/'stimulus.npy')]):
 p=subprocess.run(command,env=env,capture_output=True,text=True)
 print(command[1],p.returncode,p.stdout.strip(),p.stderr.strip(),flush=True)
 if p.returncode:raise RuntimeError('CD correction precondition or evaluation failed')
