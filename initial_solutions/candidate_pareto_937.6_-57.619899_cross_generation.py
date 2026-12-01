"""Shared Booth-selector factoring with an honest omitted column-four ZERO slot.

The former ZERO placeholder was only used to schedule a half-adder. Its
identical sum/carry are now constructed locally during column compression,
without counting the placeholder as a partial product.
"""
from __future__ import annotations
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit, MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL

class Candidate(MultiplierCircuit):
    def setup(self):
        # Conditional-compensation builds the prefix and compressor in
        # separate stages, without calling _build_circuit().
        self._fa_calls = 0
        return super().setup()

    def _build_circuit(self):
        self._fa_calls = 0
        return super()._build_circuit()

    def _fa(self, a, b, cin):
        self._fa_calls += 1
        if self._fa_calls == 4:
            p = self._xor(a, b)
            total = self._xor(p, cin)
            carry = self._or(self._and(a, b), self._and(cin, self._or(a, b)))
            return total, carry
        return super()._fa(a, b, cin)

    _USE_ABSORPTION = True
    PROD_CUT_A = 4
    PROD_CUT_B = 4
    COMP_COLS = (10, 11, 13, 15)  # Bit 18 is unreachable: output bit 18 repeats bit 17.
    ROUND_COLS: tuple[int, ...] = ()
    MAJ_COLS = (0, 1, 2, 3, 4)  # Column 4 sum is unreachable; preserve its exact carry.
    EXTRA_ONE = {4: 1}
    SIDE_MASK = 0

    def _gate(self, kind, *inputs, absorption=False):
        """Add common-factor extraction beyond tap2 absorption; preserve existing caching."""
        if kind in ('OR', 'AND') and len(inputs) == 2:
            a, b = inputs
            inner = 'AND' if kind == 'OR' else 'OR'
            an, bn = self.nodes[a], self.nodes[b]
            if an.kind == bn.kind == inner:
                common = set(an.inputs) & set(bn.inputs)
                if common:
                    shared = next(iter(common))
                    left = next(x for x in an.inputs if x != shared)
                    right = next(x for x in bn.inputs if x != shared)
                    combined = super()._gate(kind, left, right, absorption=True)
                    return super()._gate(inner, shared, combined, absorption=True)
        return super()._gate(kind, *inputs, absorption=absorption or self._USE_ABSORPTION)

    @staticmethod
    def _bit(bits, index, zero):
        if index < 0:
            return zero
        return bits[min(index, len(bits) - 1)]

    @staticmethod
    def _qsub(q, step, zero):
        return (q[min(2 * step + 1, len(q) - 1)], q[2 * step], q[2 * step - 1] if step else zero)

    def _xor(self, a, b):
        # Expose shared absorption context to tap2's gate cache.
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and_absorb(either, self._not(both))

    def _one_product_columns(self, q, m, zero, one, cut):
        cols: list[list[int]] = [[] for _ in range(OUT_WIDTH)]
        num_steps = (WIDTH + 1) // 2
        x_and = self._not(self._and(m[0], m[1]))
        x_or = self._not(self._or(m[0], m[1]))
        d = []
        for step in range(num_steps):
            h, generated_m, low = self._qsub(q, step, zero)
            if step == 0:
                generated_one = q[0]
            elif step == 4:
                generated_one = self._and(self._not(generated_m), low)
            else:
                generated_one = self._xor(generated_m, low)
            if step == 4:
                two = zero
                negative = self._and(generated_m, self._not(low))
            elif step == 0:
                two = self._and(self._not(generated_one), q[1])
                negative = q[1]
            else:
                two = self._and(self._not(generated_one), self._xor(h, generated_m))
                negative = q[2 * step + 1]
            q_bits_of_step = 9 if step == 4 else 10

            def place(col, generated_node):
                if col < cut:
                    return
                cols[col].append(generated_node)
            mk_xor_list = []
            if two != zero:
                for k in range(2):
                    mk_xor_list.append(None)
                for k in range(2, 9):
                    mk_xor_list.append(self._xor(q[2 * step + 1], self._bit(m, k, zero)))

            def get_xor(col):
                if col >= len(mk_xor_list):
                    return mk_xor_list[-1]
                return mk_xor_list[col]
            if two == zero:
                p = x_and
                generated_q = x_or
                a = self._or(self._and(generated_one, m[2]), self._and(negative, self._not(m[2])))
                b = self._or(self._and(generated_one, m[1]), self._and(negative, self._and(p, self._not(generated_q))))
                c = self._or(self._and(self._or(generated_one, negative), m[0]), d[-1])
                d_tmp = self._and(negative, generated_q)
            else:
                p = self._or(self._and(q[2 * step + 1], x_and), self._and(self._not(q[2 * step + 1]), m[1]))
                generated_q = self._and(q[2 * step + 1], x_or)
                a = self._or(self._and(generated_one, get_xor(2)), self._and(two, p))
                b = self._or(self._and(generated_one, self._and(p, self._not(generated_q))), self._and(two, m[0]))
                if step == 0:
                    c = self._and(generated_one, m[0])
                    d_tmp = generated_q
                else:
                    c = self._or(self._and(generated_one, m[0]), d[-1])
                    d_tmp = self._and(self._not(self._and(q[2 * step], q[2 * step - 1])), generated_q)
            d.append(d_tmp)
            place(2 * step, c)
            place(2 * step + 1, b)
            place(2 * step + 2, a)
            if two == zero:
                place(2 * step + 2, d_tmp)
            for k in range(3, q_bits_of_step):
                if two == zero:
                    mk = self._bit(m, k, zero)
                    val = self._or(self._and(generated_one, mk), self._and(negative, self._not(mk)))
                else:
                    if step < 3 and (step > 0 or k >= 5) and k < q_bits_of_step - 1:
                        # The k=5, step-zero Booth cell also admits the guarded
                        # MUX_XOR encoding; it saves weighted cost after compression.
                        cell_neg = negative if step == 0 else self._and(negative, self._not(self._and(generated_m, low)))
                        val = self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)
                    else:
                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))
                if k == q_bits_of_step - 1:
                    val = self._not(val)
                place(2 * step + k, val)
        assert len(cols[4]) == 3 and self.nodes[cols[4][2]].kind == 'OR'
        cols[4][2] = self.nodes[cols[4][2]].inputs[1]
        if q[0] == self.input_ids[27]:
            generated_node = self.nodes[cols[4][1]]
            assert generated_node.kind == 'OR'
            cols[4][1] = generated_node.inputs[0]
        side = 1 if q[0] == self.input_ids[9] else 2
        if self.SIDE_MASK & side:
            node = self.nodes[cols[4][0]]
            assert node.kind == 'OR'
            cols[4][0] = node.inputs[0]
        return cols

    def _product_columns_before_compensation(self, a, b, c, d, zero, one):
        cols = [[] for _ in range(OUT_TOTAL)]
        for builder, left, right, cut in ((self._one_product_columns, a, b, self.PROD_CUT_A), (self._one_product_columns, c, d, self.PROD_CUT_B)):
            product = builder(right, left, zero, one, cut)
            for col in range(OUT_WIDTH):
                cols[col].extend(product[col])
        for col in self.COMP_COLS + self.ROUND_COLS:
            cols[col].append(one)
        for col, n in sorted(self.EXTRA_ONE.items()):
            for _ in range(n):
                cols[col].append(one)
        one_sel = b[0]
        two = self._and(b[1], self._not(b[0]))
        old = self._or(self._and(one_sel, self._xor(b[1], a[4])), self._and(two, self._xor(b[1], a[3])))
        assert cols[4][0] == old
        cols[4][0] = self._or(self._and(one_sel, self._xor(b[1], a[4])), self._and(two, self._not(a[3])))
        for m, q in ((a, b), (c, d)):
            pos = self._and(self._not(q[8]), q[7])
            neg = self._and(q[8], self._not(q[7]))
            active = self._or(pos, neg)
            for k in range(2, 9):
                old = self._or(self._and(pos, m[k]), self._and(neg, self._not(m[k])))
                new = self._and(active, self._not(self._xor(q[7], m[k])))
                if k == 8:
                    old = self._not(old)
                    new = self._not(new)
                assert cols[8 + k].count(old) == 1
                cols[8 + k][cols[8 + k].index(old)] = new
        # Handoff-specific G selector for the AB column-4 contribution.
        root_node = self.nodes[cols[4][1]]
        assert root_node.kind == 'OR'
        selected, boundary = root_node.inputs
        boundary_node = self.nodes[boundary]
        assert boundary_node.kind == 'AND'
        two = boundary_node.inputs[0]
        cols[4][1] = self._or(selected, two)
        # The pre-existing statistical suppression is a true removed slot;
        # do not pad its compressor column with a fake ZERO.
        del cols[4][4]
        x, y, z = cols[9][0], cols[9][4], cols[10][4]
        assert self.nodes[x].kind == 'NOT' and self.nodes[y].kind == 'OR' and self.nodes[z].kind == 'AND'
        # Here x&y and z are mutually exclusive. Preserve the weighted sum:
        # x+y+2*z = (x XOR y)+2*((x AND y) OR z).
        del cols[9][4]
        del cols[9][0]
        del cols[10][4]
        cols[9].insert(0, self._xor(x, y))
        cols[10].insert(0, self._or(self._and(x, y), z))
        return cols

    def _compress_columns(self):
        all_columns = self._columns
        zero, one = (self._zero, self._one)
        for col in range(OUT_TOTAL):
            compressor_index = 0
            if col == 4:
                # Preserve both original carries and their ordering despite
                # removing the discarded ZERO slot before slot accounting.
                g, one_bit, cd = (all_columns[col].pop(), all_columns[col].pop(), all_columns[col].pop())
                first_sum, first_carry = self._add3(g, one_bit, cd)
                all_columns[col].append(first_sum)
                all_columns[col + 1].append(first_carry)
                first_sum, ab = (all_columns[col].pop(), all_columns[col].pop())
                second_sum, second_carry = self._add3(first_sum, ab, zero)
                all_columns[col].append(second_sum)
                all_columns[col + 1].append(second_carry)
                compressor_index = 2
            while len(all_columns[col]) >= 3:
                x0, x1, x2 = (all_columns[col].pop(), all_columns[col].pop(), all_columns[col].pop())
                # Carry-only compression discards a sum only when its downstream
                # output cone is absent; the other columns retain original behavior.
                if col in self.MAJ_COLS and x0 not in (zero, one) and (x1 not in (zero, one)) and (x2 not in (zero, one)):
                    x0x2 = self._and(x0, x2)
                    x1_or_x0x2 = self._or(x1, x0x2)
                    x0_or_x2 = self._or(x0, x2)
                    carry = self._and(x1_or_x0x2, x0_or_x2)
                    compressor_index += 1
                    if col + 1 < OUT_TOTAL:
                        all_columns[col + 1].append(carry)
                    continue
                if col == 3 and compressor_index <= 1:
                    ac = self._and(x0, x2)
                    b_or_ac = self._or(x1, ac)
                    a_or_c = self._or(x0, x2)
                    carry = self._and(b_or_ac, a_or_c)
                    total = self._xor(b_or_ac, a_or_c)
                else:
                    total, carry = self._add3(x0, x1, x2)
                compressor_index += 1
                all_columns[col].append(total)
                if col + 1 < OUT_TOTAL:
                    all_columns[col + 1].append(carry)

    def _build_outputs(self):
        all_columns = self._columns
        zero, one = (self._zero, self._one)
        carry = None
        outputs = []
        for col, bucket in enumerate(all_columns):
            bucket = bucket or [zero]
            if carry is None:
                outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])
            elif len(bucket) == 1 and bucket[0] == zero:
                outputs.append(carry)
                carry = zero
            elif len(bucket) == 1 and bucket[0] == one:
                outputs.append(self._not(carry))
            elif len(bucket) == 1:
                outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))
                carry = self._and(bucket[0], carry)
            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)
        self.output_ids = [zero] * 6 + outputs[6:18] + [outputs[17]]

    def xor_operands(self, n):
        node = self.nodes[n]
        if node.kind != 'AND':
            return None
        for a, b in (node.inputs, node.inputs[::-1]):
            na, nb = (self.nodes[a], self.nodes[b])
            if na.kind == 'OR' and nb.kind == 'NOT':
                inner = self.nodes[nb.inputs[0]]
                if inner.kind == 'AND' and set(inner.inputs) == set(na.inputs):
                    return na.inputs
        return None

    def _and(self, a, b):
        for n, x in ((a, b), (b, a)):
            node = self.nodes[n]
            if node.kind != 'NOT':
                continue
            ml = self.xor_operands(node.inputs[0])
            hm = self.xor_operands(x)
            if not ml or not hm:
                continue
            overlap = set(ml) & set(hm)
            if len(overlap) != 1:
                continue
            mid = next(iter(overlap))
            low = next((i for i in ml if i != mid))
            high = next((i for i in hm if i != mid))
            if not all((self.nodes[i].kind in ('IN_B', 'IN_D') for i in (low, mid, high))):
                continue
            union = self._or(mid, low)
            intersection = super()._and(mid, low)
            return super()._and(self._not(super()._and(high, union)), self._or(high, intersection))
        return super()._and(a, b)

    def _product_columns(self, a, b, c, d, zero, one):
        """Generate partial products, remove selected slots and append G(X)."""
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        del columns[4][3]
        # X refers to nodes in the original pre-compression prefix.
        # The original node IDs 29 and 30 are d[0], d[1]; the raw
        # OR-with-ZERO insertion buffer is logically redundant.
        columns[4].append(self._or(d[0], d[1]))
        return columns


_FusionParent = Candidate
class Candidate(_FusionParent):
    def _product_columns(self, *args):
        cols = super()._product_columns(*args)
        # Simplify one AB generated cell; the CD bit at slot 5 is irrelevant
        # after the first two compressors have been co-designed below.
        assert self.nodes[cols[4][1]].kind == 'OR'
        cols[4][1] = self.nodes[cols[4][1]].inputs[1]
        cols[4][5] = self._one
        return cols

    def _compress_columns(self):
        self._fusion_calls = 0
        self._fusion_bits = None
        return super()._compress_columns()

    def _add3(self, x, y, z):
        index = self._fusion_calls
        self._fusion_calls += 1
        if index == 0:
            assert y == self._one
            self._fusion_bits = (x, z)
            return self._not(self._xor(x, z)), self._or(x, z)
        if index == 1:
            assert z == self._zero and self._fusion_bits is not None
            p, q = self._fusion_bits
            assert x == self._not(self._xor(p, q))
            return self._xor(x, y), self._and(y, x)
        return super()._add3(x, y, z)

def build_circuit():
    return Candidate()._build_circuit()
