"""Bias-guided selective low-output rounding offset trials.

Parent full evaluator signed raw bias +0.2191387496 real units; a 16- or
32-raw-code increment offsets under-estimation by 0.125 or 0.25 real units.
This adjusts only output constants, leaving partial-product layout intact.
"""
from pathlib import Path
import subprocess,json
root=Path('/home/guoliang/multiplier')
folder=root/'experiments/4/candidate_g0004_0007/deep_optimization'
base=(root/'experiments/4/candidate_g0004_0007/parent.py').read_text()
old='self.output_ids = [zero] * 6 + outputs[6:18] + [outputs[17]]'
assert base.count(old)==1
for bit in (4,5,4+5):
    bits= [bit] if bit<6 else [4,5]
    prefix='['+ ', '.join('one' if i in bits else 'zero' for i in range(6))+']'
    path=folder/f'output_bias_{"_".join(map(str,bits))}.py'
    path.write_text(base.replace(old, f'self.output_ids = {prefix} + outputs[6:18] + [outputs[17]]'))
    result=subprocess.run(['python','gate_cost.py',str(path)],cwd=root,text=True,capture_output=True,check=True)
    print(path.name,'cost',result.stdout.strip(),flush=True)
    result=subprocess.run(['python','eval.py',str(path),'--stimulus-file',str(root/'stimulus.npy')],cwd=root,text=True,capture_output=True,check=True)
    print(path.name,'eval',result.stdout.strip(),flush=True)
