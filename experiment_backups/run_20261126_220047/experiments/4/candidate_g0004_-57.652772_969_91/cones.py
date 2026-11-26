"""Trace local ancestry of parent B's selected compensation terms."""
exec(open('/home/guoliang/multiplier/experiments/4/candidate_g0004_0009/provenance.py').read().split('for n in (94')[0])
for start in (94,230,414,415,416,689,722):
 print('\nROOT',start)
 seen=set()
 def trace(n,depth):
  if n in seen or depth>4:return
  seen.add(n); node=c.nodes[n]
  print(' '*depth,n,node.kind,node.inputs)
  if node.kind not in ('IN_A','IN_B','IN_C','IN_D'):
   for i in node.inputs:trace(i,depth+1)
 trace(start,0)
