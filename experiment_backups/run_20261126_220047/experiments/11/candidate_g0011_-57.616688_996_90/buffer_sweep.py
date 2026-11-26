from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'primitive_direct.py').read_text()
terms=[('columns[5].append(self.add(\'OR\', g_6, zero))','columns[5].append(g_6)'),('columns[4].append(self.add(\'OR\', g_5, zero))','columns[4].append(g_5)'),('columns[5].append(self.add(\'OR\', g_6, zero))','columns[5].append(g_6)'),('columns[5].append(self.add(\'OR\', g_8, zero))','columns[5].append(g_8)'),('columns[6].append(self.add(\'OR\', g_9, zero))','columns[6].append(g_9)')]
# For the two identical g_6 replacement strings apply first vs second distinctly.
for mask in range(1,32):
 t=s
 for idx,(a,b) in reversed(list(enumerate(terms))):
  if mask>>idx&1:
   if idx==0:t=t.replace(a,b,1)
   elif idx==2:
    needle='    def _product_columns_before_compensation_previous_previous'
    p=t.index(needle)
    t=t[:p]+t[p:].replace(a,b,1)
   else:t=t.replace(a,b,1)
 (r/f'buffer_{mask:02d}.py').write_text(t)
