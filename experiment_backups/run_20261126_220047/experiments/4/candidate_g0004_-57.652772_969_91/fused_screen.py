"""Screen exact compressor and output rewrites for fused B architecture."""
from pathlib import Path
import subprocess,sys
root=Path('/home/guoliang/multiplier'); directory=root/'experiments/4/candidate_g0004_0009'
base=(directory/'trial_b_only_col4.py').read_text()
variants={
'fa_majority':base.replace('if col == 3 and compressor_index <= 1:', 'if col in (3, 4) and compressor_index <= 1:'),
'fa_no_special':base.replace('if col == 3 and compressor_index <= 1:', 'if False:'),
'carry5':base.replace('col < 7 else','col < 5 else'),
'carry6':base.replace('col < 7 else','col < 6 else'),
'carry8':base.replace('col < 7 else','col < 8 else'),
'absorb_off':base.replace('_USE_ABSORPTION = True','_USE_ABSORPTION = False'),
'new_xor_final':base.replace('outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))','outputs.append(self._or(bucket[0], carry) if col < 7 else super()._xor(bucket[0], carry))'),
'no_output_18':base.replace('for col, bucket in enumerate(all_columns[:18]):','for col, bucket in enumerate(all_columns):'),
}
for name,text in variants.items():
    path=directory/f'trial_fused_{name}.py'; path.write_text(text)
    p=subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True)
    print(name,p.stdout.strip(),p.stderr[-200:],flush=True)
