# Low-column gate cleanup: verified no improvement

Immutable parent and assigned heuristic handoff are identical. Frozen parent: `gate_cost.py` weighted cost **986.2**, pre-compression slots **93**, and `eval.py --stimulus-file /home/guoliang/multiplier/stimulus.npy` EVM **-57.90019115841574 dB**, bias **0.2191387496264125**, RMSE **0.30734786025452343**, maximum error **0.796875**, MAE **0.2610722666363038** (1,050,624 cases). Parent is already the archived Pareto record `(986.2, -57.90019115841574, 93)`; identical trials do not constitute a new Pareto improvement.

Pre-compression column slots 0–7: `[0,0,0,0,5,7,8,8]`; post-compression bucket counts 0–8: `[0,0,0,0,1,1,2,1,2]`. The col4/5 single-row output bits are not retained, but their carry paths feed the two col6 operands. The first output boundary's **ordered inputs** are `(compressed_column_6_operand_0, compressed_column_6_operand_1)`; **joint outputs** `(raw_bit_6_rounding_predicate, carry_into_column_7)` equal `(x XOR y, x AND y)`. Exhaustive four-combination legal-input interface proof is recorded in `boundary_verification.json`. The bit-6 signal is directly the retained output and supplies evaluator rounding; col6 carry reaches col7, whose single compressed operand `z` and carry produce output bit7 `z OR carry` and onward carry `z AND carry`. The separate col6 and col7 inputs are not constrained by the invalid implication shortcuts; no independent don't-cares were assumed. No sign correction is added in these columns; the surrounding output tail and compensation constants in columns 10, 11, 13, 15, 18 remain untouched. Product slots and compressor paths remain in the parent.

| Local trial | Weighted cost | EVM dB | Slots | Outcome |
|---|---:|---:|---:|---|
| native XOR, exact | 991.2 | -57.900191 | 93 | strictly dominated by parent |
| sum-of-products XOR, exact | 987.2 | -57.900191 | 93 | strictly dominated by parent |
| replace bit6 sum by OR | 985.2 | -54.652413 | 93 | violates strict EVM limit |
| replace bit6 sum by AND | 984.2 | -51.433798 | 93 | violates limit |
| replace bit6 sum by first operand | 984.2 | -52.382080 | 93 | violates limit |
| replace bit6 sum by second operand | 984.2 | -53.155332 | 93 | violates limit |
| replace retained-region XOR by native XOR | 991.2 | -57.900191 | 93 | dominated |
| replace retained-region XOR by OR | 981.2 | -6.708595 | 93 | violates limit |
| carry predictor OR | 986.2 | -48.231962 | 93 | violates limit |
| carry predictor first operand | 986.2 | -51.776351 | 93 | violates limit |
| carry predictor second operand | 986.2 | -49.998541 | 93 | violates limit |

All trials used complete `gate_cost.py` and full external-stimulus `eval.py` (no alternative stimulus); exact local alternatives passed exhaustive truth-table proof and 4,104 deterministic external-stimulus raw-output sample equality checks, **not** formal whole-circuit verification. Every full-score exact alternative had unchanged complete EVM; no approximate trial met strict EVM `< -57.6`. No SAT synthesis plugin was available/invoked here; synthesis status **not attempted**, not UNSAT. Local 2-input interface OR/AND/XOR costs are 1/1/2 with parent's available shared XOR decomposition; inserted-cone cost is measured reliably by complete-circuit cost differences (+5 and +1 exact; approximations as above), avoiding double counting shared gates. Further untested predictor proposals were rejected rather than delivered. Restored the unchanged original parent, whose weighted cost and EVM were rechecked at the assigned target. Source inspection confirms no `_optimize_boolean_graph`, completed-DAG reconstruction, global replay, or replacement of `self.nodes`, `input_ids`, or `output_ids` from another Circuit.
