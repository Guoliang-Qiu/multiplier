# Local low-boundary cleanup, candidate g0001_0004

Frozen parent: `../parent.py`; immutable handoff: `../partial_product_candidate.py`.
The frozen parent and assigned target had identical source and measured weighted cost 963.2, precompression column slots 90, and full-stimulus EVM -57.61668813404249 dB. Full-stimulus bias 0.2743692602562858, RMSE 0.3175450484969813, max error 0.9765625, MAE 0.2674444172582199. All evaluations used `/home/guoliang/multiplier/stimulus.npy` (1,050,624 four-input cases).

## Boundary and local specification
Input ordering is LSB-first buses a,b,c,d; prefix product columns 0–3 are empty, column 4 contains two variable slots and constant ONE, column 5 contains six slots, column 6 nine. Other constant compensation occupies columns 10,11,13,15; column 18 is discarded. The early compensation half-adder observes two AB column-4 terms and inserts their joint sum/carry into columns 4/5. The last correction observes `x` (AB Booth term from column 6), `y` (CD column-4 term), `z` (AB column-4 term), and constructs `u=y|z`, `v=y&z`; its *joint* outputs are `h=v|(x XOR u)` in column 5 and `j=x&u` in column 6. Existing numeric node references in the parent refer to these construction-time terms and should not be treated as portable semantic IDs.

The exact interface from columns <=5 to the retained path consists of their compressor carry signals entering columns 5 and 6; discarded final bits 4 and 5 do not imply discarded compression carries. After compression column 6 has rows `(p,q)`; its bit-6 rounding output is `p XOR q`, while carry to column 7 is `p AND q`. Column 7 has a single row `r` and its retained bit is `r OR (p AND q)`; further carry propagation consumes the bit-7 state and higher rows. The output vector `(bit6, carry7)` is a **joint** XOR/AND half-adder relation over legal `(p,q)`, not two independently don't-cared outputs. The per-column compressor carry vector and row fanouts are all preserved by the parent; output bits 0–5 are constant zero and output bit 18 repeats output bit 17. The surrounding compressor columns 6+ and final output logic consume these signals; the low output column-5 carry is zero after the sole post-compression row and does not substitute for the compressor carry into column 6.

Offline SAT inspection of parent input dependencies found column-4 two slots reach `(1,0)`, `(0,1)`, and `(1,1)`, so exact constant-aware carry `A|B` is not reducible to a sole slot. SAT also found reachable `(p,q)=(1,1)`, ruling out the tempting exclusive OR-to-OR substitution. These are reachability witnesses, not a claimed exhaustive proof of a candidate replacement. No exact synthesized replacement was accepted (synthesis status: UNKNOWN/no cheaper certified network; local cost and inserted-cone cost: N/A). The unchanged parent has bitwise identical outputs by source identity; no sampled approximation is called a formal proof.

## Construction-time trials and full verification
Both explicit local trials retained the exact `p&q` carry into bit 7, changing only the bit-6 rounding predicate. They preserved all 90 precompression slots, and did not rewrite a completed DAG.

| Trial | rounding bit | gate cost | EVM dB | bias | RMSE | max error | decision |
|---|---|---:|---:|---:|---:|---:|---|
| frozen parent | `p XOR q` | 963.2 | -57.61668813404249 | 0.2743692602562858 | 0.3175450484969813 | 0.9765625 | keep |
| `trial_ha.py` | `p OR q` | 962.2 | -55.10895359608668 | 0.18079106291832284 | 0.42383036876430674 | 1.328125 | reject: EVM limit |
| `trial_and.py` | `p AND q` | 961.2 | -51.08152759164659 | 0.43086815995779654 | 0.6738502165382928 | 1.53125 | reject: EVM limit |

An initial `trial_ha.py` variant only changed an unreachable branch: full gate cost and EVM were identical to the parent; it was not counted as an improvement. The parent is already present in the current archive with objectives `(963.2, -57.61668813404249, 90)`; archive also includes cost 958.2/EVM -57.77611271366918/slots 93. Neither approximation meets strict EVM < -57.6 dB; no eligible new Pareto trade-off. Restored immutable verified parent as delivery. The local approximation changes affect exact rounding-boundary cases where `p=q=1` (OR changes bit 6 to 1), or `p!=q` (AND changes bit 6 to 0), accounting for substantial EVM degradation; no boundary case is omitted from full-stimulus results.
