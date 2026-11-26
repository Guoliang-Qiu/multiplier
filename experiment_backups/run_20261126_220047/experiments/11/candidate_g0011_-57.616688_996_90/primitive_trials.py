from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'fusion_step0.py').read_text()
# No MUX_XOR cells: exact local decompose into standard kit primitives.
s=s.replace('self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)','self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)')
s=s.replace('self._mux_xor(one_digit, m[k], two_digit, m[k - 1], old_correction)','self._mux_xor(one_digit, m[k], two_digit, m[k - 1], old_correction)')
# Expansion is performed after all parent observations so node IDs are stable.
needle='        return columns\n\ndef build_circuit():'
insert='''        # Local cell expansion at the row boundary: no global graph rewrite.
        for bucket in columns:
            for i, signal in enumerate(bucket):
                node = self.nodes[signal]
                if node.kind == 'MUX_XOR':
                    a0, b0, c0, d0, e0 = node.inputs
                    bucket[i] = self._xor(e0, self._or(self._and(a0, b0), self._and(c0, d0)))
        return columns\n\ndef build_circuit():'''
assert needle in s
s=s.replace(needle,insert)
(r/'primitive_fused.py').write_text(s)
