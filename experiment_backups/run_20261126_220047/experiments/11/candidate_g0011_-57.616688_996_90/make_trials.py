from pathlib import Path
root=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(root/'trial_a.py').read_text()

def make(name, edits):
 t=s
 for old,new in edits:
  assert old in t,old
  t=t.replace(old,new)
 (root/name).write_text(t)

# Transfer parent B's step-zero selector as a late, exact local rewrite;
# the late placement preserves node IDs used by the original corrections.
insert='''        for m, q in ((a, b), (c, d)):
            one_digit = q[0]
            two_digit = self._and(self._not(one_digit), q[1])
            for k in range(3, 9):
                old = self._or(self._and(one_digit, self._xor(q[1], m[k])),
                               self._and(two_digit, self._xor(q[1], m[k - 1])))
                new = self._mux_xor(one_digit, m[k], two_digit, m[k - 1], q[1])
                if old in columns[k]:
                    columns[k][columns[k].index(old)] = new
'''
make('fusion_step0.py',[('        return columns\n\ndef build_circuit():',insert+'        return columns\n\ndef build_circuit():')])
make('fusion_step0_correction.py',[('        return columns\n\ndef build_circuit():',insert+'        return columns\n\ndef build_circuit():'),('cell_neg = self._and(negative, self._or(generated_one, two))','cell_neg = self._and(negative, self._not(self._and(generated_m, low)))')])
# XOR primitive, tested as a true alternative in an otherwise unchanged graph.
make('native_xor.py',[('return self._and_absorb(either, self._not(both))','return self._gate("XOR", a, b)')])
# Remove unnecessary redundant in-construction NOT/XOR matcher and use
# the kit's standard AND (local Booth selectors are still unchanged).
start=s.index('    def xor_operands(')
end=s.index('    def _product_columns_before_compensation_previous(',start)
make('without_and_pattern.py',[(s[start:end],'')])
