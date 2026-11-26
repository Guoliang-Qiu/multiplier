from pathlib import Path
f=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
s=(f/'trial_clean.py').read_text()
a=s.index('    def _gate(self, kind, *inputs, absorption=False):')
b=s.index('    def _compress_columns(self):',a)
s=s[:a]+s[b:]
s=s.replace('        self._local_factoring = True\n','')
s=s.replace('''        if q[0] == self.input_ids[9]:
            cols[2][:] = [zero, one]
        else:
            cols[2][:] = [zero, one]
''','''        cols[2][:] = [zero, one]
''')
(f/'trial_delivery.py').write_text(s)
