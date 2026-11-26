from pathlib import Path
p=Path(__file__).parent
base=(p/'trial0.py').read_text()
for name,ca,cb,saturated,top in [
 ('fusion23',2,3,True,True),('fusion32',3,2,True,True),('fusion33',3,3,True,True),
 ('fusion43',4,3,True,True),('fusion34',3,4,True,True),('fusion22',2,2,True,True),
 ('topoff',2,2,True,False)]:
 s=base.replace('PROD_CUT_A = 2','PROD_CUT_A = '+str(ca)).replace('PROD_CUT_B = 2','PROD_CUT_B = '+str(cb))
 s=s.replace('''        assert len(cols[3]) == 2
        node = self.nodes[cols[3][1]]
        assert node.kind == 'OR'
        cols[3][1] = node.inputs[0]''','''        if len(cols[3]) == 2:
            node = self.nodes[cols[3][1]]
            assert node.kind == 'OR'
            cols[3][1] = node.inputs[0]''')
 s=s.replace('''        for column, position in ((2, 2), (2, 0)):
            del all_columns[column][position]''','''        for column, position in ((2, 2), (2, 0)):
            del all_columns[column][position]''')
 if saturated:
  s=s.replace('''                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, lower))''','''                        val = (self._and(self._or(generated_one, two), lower)
                               if k == q_bits_of_step - 1 and step < 4 else
                               self._or(self._and(generated_one, get_xor(k)), self._and(two, lower)))''')
 if not top:
  s=s.replace('''        for k in range(2, 9):
            # Parent two's exact top Booth row identity; keep low boundaries intact.''','''        for k in range(2, 2):
            # Disable optional local top-row factoring for measurement.''')
 (p/(name+'.py')).write_text(s)
