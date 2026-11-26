# Deep optimization: bounded local gate cleanup

Assigned candidate: `generations/4/candidate_g0004_0006.py`. The immutable handoff and original parent are byte-identical (SHA256 `e30bcefb84adff526a55fe2e99a132cd98b731b07c0a4cce5baf3f1d44210a54`), and the assigned delivery candidate already has that exact source. The tested source implements all three real stages, retains MUX_XOR with the tap2 port order, and does not perform global graph reconstruction.

All costs below are output-reachable weighted gate costs; all slots are the pre-compression count. The external full stimulus is `/home/guoliang/multiplier/stimulus.npy` (1,050,624 cases); gate cost and accuracy were obtained with the workspace `gate_cost.py` and `eval.py --stimulus-file ...`.

| Trial | Scope | Cost | Slots | Full EVM (dB) | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| Frozen parent, reverified delivery | Existing three-stage construction | 996.8 | 92 | -57.99331559074916 | Retained fallback |
| `carry_sop.py` | Exact column-five majority carry decomposition | 996.8 | 92 | -57.99331559074916 | Equal objectives, no Pareto gain; all 1,050,624 raw 19-bit outputs equal parent on the configured stimulus (sample-based, not formal) |
| `carry_alt.py` | Alternate exact column-five majority expression | 996.8 | 92 | Not run: no cost/slot benefit | Discarded |
| `step4_sign_mux.py` | Replace step-four high-cell AND/OR selector with MUX_XOR | 1018.4 | 92 | Not run: increases cost without improving mathematical function | Discarded |
| 55 single-column compressor triplet selections and 28 operand permutations | Exact bounded compressor ordering/permutation, columns 4–17 | Minimum 996.8 | 92 | Not run: no cost/slot benefit | Discarded |

Complete delivered metrics: EVM **-57.99331559074916 dB**, weighted gate cost **996.8**, partial-product count **92**, raw-reference bias **+0.27374534532573025** real units, rounded-reference RMSE **0.30407027879248544**, maximum absolute error **0.796875**, MAE **0.2590682938782095**. It clears the strict -57.6 dB cutoff. Its objectives are already present in the cross-generation archive (generation 1), and no screened cleanup gave a defensible non-dominated improvement. Therefore the verified original parent is retained rather than delivering an unmeasured rewrite.

Delivery source inspection: no `_optimize_boolean_graph`, whole-circuit replay, completed-DAG reconstruction, or replacement assignment for `self.nodes`/`self.input_ids`/`self.output_ids` from another Circuit. The only `self.output_ids =` assembles this candidate's actual 19-bit output at the end of `_build_outputs`.
