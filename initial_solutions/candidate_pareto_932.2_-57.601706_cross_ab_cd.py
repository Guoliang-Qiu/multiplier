"""Joint Booth products with honest column-four deletion and selector reuse.

The dropped column-four signal has no weighted slot. A local half-adder
preserves its original carry-only compression path without a fake ZERO slot.
Step-zero Booth sign cells reuse the live negative selector via MUX_XOR.
"""
from __future__ import annotations
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit, MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL

class Candidate(MultiplierCircuit):
    _USE_ABSORPTION = True
    PROD_CUT_A = 4
    PROD_CUT_B = 4
    COMP_COLS = (10, 11, 13, 15)  # Bit 18 is unreachable: output bit 18 repeats bit 17.
    ROUND_COLS: tuple[int, ...] = ()
    MAJ_COLS = (0, 1, 2, 3, 4)  # Column 4 sum is unreachable; preserve its exact carry.
    EXTRA_ONE = {}
    SIDE_MASK = 2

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
                if step == 4 and q[0] == self.input_ids[9]:
                    # Exact Booth correction redistribution: at weight 2**9,
                    # N*(m0 XOR m1)+2*N*~m0*~m1 = N*~m0+N*~m1.
                    b = self._or(self._and(generated_one, m[1]), self._and(negative, self._not(m[0])))
                    second_b = self._and(negative, self._not(m[1]))
                else:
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
            if step == 4 and q[0] == self.input_ids[9]:
                place(2 * step + 1, second_b)
            place(2 * step + 2, a)
            if two == zero and (step != 4 or q[0] != self.input_ids[9]):
                place(2 * step + 2, d_tmp)
            for k in range(3, q_bits_of_step):
                if two == zero:
                    mk = self._bit(m, k, zero)
                    val = self._or(self._and(generated_one, mk), self._and(negative, self._not(mk)))
                else:
                    if step < 3 and (step > 0 or k > 4) and k < q_bits_of_step:
                        # For negative Booth digits, active iff lower digit pair is not 11.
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
        # Statistical substitution of column 4, slot 4.
        del cols[4][4]
        return cols

    def _compress_columns(self):
        all_columns = self._columns
        zero, one = (self._zero, self._one)
        for col in range(OUT_TOTAL):
            compressor_index = 0
            while len(all_columns[col]) >= 3 or (col == 4 and compressor_index == 0 and len(all_columns[col]) >= 2):
                if col == 4 and compressor_index == 0:
                    # The suppressed fourth-column contribution is absent from
                    # the pre-compression layout. Use a half-adder first so the
                    # two remaining high-priority bits retain their carry path.
                    x0, x1 = all_columns[col].pop(), all_columns[col].pop()
                    x2 = zero
                else:
                    x0, x1, x2 = (all_columns[col].pop(), all_columns[col].pop(), all_columns[col].pop())
                # Carry-only compression discards a sum only when its downstream
                # output cone is absent; the other columns retain original behavior.
                if col in self.MAJ_COLS and x0 not in (zero, one) and (x1 not in (zero, one)) and (x2 not in (zero, one)):
                    carry = self._or(self._and(x0, x2), self._and(x1, self._or(x0, x2)))
                    compressor_index += 1
                    if col + 1 < OUT_TOTAL:
                        all_columns[col + 1].append(carry)
                    continue
                if col == 5 and not all_columns[col] and all(n not in (zero, one) for n in (x0, x1, x2)):
                    # Column 5 sum is masked; preserve exact majority carry to column 6.
                    total = zero
                    carry = self._or(self._and(x0, x2), self._and(x1, self._or(x0, x2)))
                elif col == 3 and compressor_index <= 1:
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
                if col == 17:
                    # Sign output repeats bit 17; its carry-out has no consumer.
                    # The two AND terms below are exclusive by bucket[0].
                    total = self._mux_xor(bucket[0], self._not(bucket[1]),
                                          self._not(bucket[0]), bucket[1], carry)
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
        """Remove original weighted slots; inject explicit local compensation before compression."""
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        del columns[4][1]
        columns[5].append(one)
        # Expose the four retained, genuinely weighted column-4 product bits.
        # The first (CD) half-adder and the following carry-only majority
        # consume precisely these bits; the sum of the second is unreachable.
        self._linked_column4 = tuple(columns[4])
        return columns

    def _add3(self, x, y, z):
        if z == self._one and getattr(self, '_linked_column4', None) is not None:
            # The first column-5 constant-aware compressor receives the two
            # column-4 carries A=cd_x&cd_y and
            # T=maj(cd_x XOR cd_y, ab_z, ab_w).  Compute its two outputs
            # together using the original generated product bits:
            # A|T = A | (ab_z&ab_w) | ((cd_x|cd_y)&(ab_z|ab_w)),
            # A&T = A & ab_z & ab_w,
            # 1+A+T = (XNOR(A,T)) + 2*(A|T).
            cd_x, cd_y, ab_z, ab_w = self._linked_column4[2], self._linked_column4[3], self._linked_column4[0], self._linked_column4[1]
            self._linked_column4 = None
            a = self._and(cd_x, cd_y)
            assert a in (x, y), 'expected the first column-4 half-adder carry'
            both_ab = self._and(ab_z, ab_w)
            carry = self._or(a, self._or(both_ab, self._and(self._or(cd_x, cd_y), self._or(ab_z, ab_w))))
            total = self._or(self._not(carry), self._and(a, both_ab))
            return total, carry
        return super()._add3(x, y, z)


# Joint four-product-bit column-5 output approximation.
_CrossParent = Candidate
class Candidate(_CrossParent):
    def _add3(self, x, y, z):
        if z == self._one and getattr(self, '_linked_column4', None) is not None:
            ab_x, ab_y, cd_x, cd_y = self._linked_column4
            self._linked_column4 = None
            a = self._and(cd_x, cd_y)
            assert a in (x, y)
            both = self._and(ab_x, ab_y)
            carry = self._or(a, self._or(both, self._and(self._or(cd_x, cd_y), self._or(ab_x, ab_y))))
            return self._not(carry), carry
        return super()._add3(x, y, z)

def build_circuit():
    return Candidate()._build_circuit()
