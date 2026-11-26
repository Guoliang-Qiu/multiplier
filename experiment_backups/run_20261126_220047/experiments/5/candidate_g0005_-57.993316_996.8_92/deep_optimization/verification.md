# Local gate-cleanup verification

Frozen handoff and original parent were identical. The original parent is retained because no tested local rewrite improved an eligible Pareto trade-off.

| Source / trial | Weighted gate cost | EVM dB (full) | Slots before compression | Bias | RMSE | Maximum error | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen parent and delivered target | 996.8 | -57.99331559074916 | 92 | 0.27374534532573025 | 0.30407027879248544 | 0.796875 | Passes strict -57.6 threshold; archive contains this point |
| Exact local output bit-five majority factorization | 996.8 | -57.99331559074916 | 92 | 0.27374534532573025 | 0.30407027879248544 | 0.796875 | Full gate_cost.py and eval.py run; no cost advantage |
| Four local compressor schedules (last_three, constants_first, reverse_buckets, zeros_first) | 996.8 each | Not run (no advantage) | 92 each | — | — | — | Each had 0/4096 raw-output mismatches on deterministic external-stimulus subset; no saving |
| First-row selector substitution | 996.8 | Not run (no advantage) | 92 | — | — | — | 0/8192 raw-output mismatches on external subset; no saving |
| Top-row selector XOR identity | 1000.8 | Not run (worse cost) | 92 | — | — | — | 0/8192 raw-output mismatches on external subset; cost rises by 4.0 |

All partial-product slots count original constants, compensation terms, and repeated uses. Parent compressor consumes first triplets and uses inherited `_add3`; output bit five generates only the needed carry. The archive has nondominated points spanning 953.2–1067.2 cost, -57.616688 to -58.349556 EVM dB, and 90–101 slots, including the parent point 996.8/-57.99331559074916/92. No deletion-layout search was restarted. Sample-based equality checks are not formal proofs. The one-cone carry identity `xy | ((x|y)&carry) == (x|y)&(carry|xy)` is algebraically exact for all three input bits.

Evaluator stimulus: `/home/guoliang/multiplier/stimulus.npy` (1,050,624 cases). Full evaluation commands used `PYTHONPATH=/home/guoliang/open_question_solver python gate_cost.py <source>` and `PYTHONPATH=/home/guoliang/open_question_solver python eval.py <source> --stimulus-file /home/guoliang/multiplier/stimulus.npy`. Parent full error rate 0.9884830348440545; MAE 0.2590682938782095; weighted reachable counts AND 347, OR 345, XOR 20, NOT 206, MUX_XOR 51. No post-build graph optimizer is present in the delivered parent.
