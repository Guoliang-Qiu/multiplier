from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_clean.py').read_text()
# Parent B's col-4 splitting is not transferable without changing the
# compressor ordering, so vary only a tiny low observation independently.
for side in ['0','1','2','3']:
 text=src.replace('cols[3][1] = node.inputs[0]','cols[3][1] = node.inputs['+str(int(side)%2)+']')
 if int(side)>1:
  text=text.replace('columns[3][:] = [columns[3][0], low]','columns[3][:] = [columns[3][0], high]')
 (folder/('trial_g'+side+'.py')).write_text(text)
