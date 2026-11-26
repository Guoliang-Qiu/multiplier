# Frozen-parent boundary cleanup and verification

All metrics use `/home/guoliang/multiplier/stimulus.npy` (1,050,624 four-input cases), authoritative `gate_cost.py` and `eval.py`, and weighted costs (AND=OR=1, XOR=3, NOT=0). No global graph optimizer, graph replay, or candidate reconstruction was used. Candidate-only experiments are in this directory.

## Frozen parent, handoff, archive

| Circuit | Gate cost | Pre-compression slots | EVM dB | Bias (raw reference minus circuit, real units) | RMSE | Maximum absolute error |
|---|---:|---:|---:|---:|---:|---:|
| Original frozen parent | 1049 | 99 | -58.22801352282732 | 0.2813603436505353 | 0.295964127747772 | 0.7265625 |
| Heuristic handoff | 1063 | 98 | -58.291617784559755 | 0.26568061427066203 | 0.2938047836767546 | 0.671875 |

The parent is a cost/EVM/slot trade-off relative to the handoff (cheaper, less accurate, one extra slot). Current cross-generation archive includes (1020.2, -58.291617784559755, 99), which dominates the handoff (1063, -58.291617784559755, 98) **only on the first two axes, not the third**; it does not dominate either when all three objectives are considered. The archive also contains (972.2, -58.026732013627964, 93), (960.2, -57.84158629896105, 92), and (1067.2, -58.34955620145295, 101). Compare all three objectives, not cost alone.

## Exact stage boundary

`trace.py` records pre/post compression column slots and all immediate fanout consumers at the output-stage interface. Input order `(a,b,c,d)`, each LSB first. Each product uses a Booth-like selector over its multiplier, weighted corrected partial products, with constants at columns 2, 10, 11, 13, 15, 18. The parent's additional local compensation slots at 3 and 4 are retained; all slots, including repeats and constants, are counted (99). Construction order is product generation, compressor, output assembly.

After compression, columns 0-1 are empty, col2 is `(ZERO,ZERO)`; cols 3,4,5 have one reduced sum each but **no output or carry fanout**: since output carry initializes as `None` and remains `None` through each one-bit bucket, outputs 0-5 are replaced by ZERO. Their compression carries *do* flow to higher columns. The low cone's jointly required boundary outputs are the two reduced col6 bits (`u`, `v`) and their carry from compression into col6, plus the reduced col7 bit (`w`) and col7 compressor-generated carry into col8; all are simultaneous functions of the original Booth selector and compensated columns, not independently arbitrary don't-cares. Output stage computes bit6 = `u XOR v`, carry7 = `u AND v`; bit7 = `w XOR carry7`, carry8 = `w AND carry7`. Quantization uses `(signed_raw+64)//128`; bit6 is therefore the rounding predicate, and the col7/col8 carry paths affect retained bits. Column 6 interface bits have both sum and carry consumers; col7 reduced bit has both sum and carry consumers. Column-3 through -5 *final sums* have no consumer, but their earlier compressor carries have downstream fanouts. The sign-extension output is copied from bit17, and constants at 10/11/13/15/18 must remain in downstream paths.

Exhaustively enumerating the full independent multiplier/Booth interface is not feasible here; no SAT or exact truth-table synthesis call was made. Exact local rewrites below have a stronger **syntactic graph identity check** against the frozen parent (`compare_exact.py`), covering all input and output IDs and all nodes. This proves identical circuit outputs for every input, not just sampled EVM. A boundary network distinct from the parent has not been proven; no approximate subset screening result was promoted without complete evaluation.

## Local construction-time trials

| Trial | Local action | Full weighted cost / slots | Complete EVM dB | Status |
|---|---|---:|---:|---|
| `trial_exact_shared_carry.py` | Reuse locally computed carry in col3 sum | 1049 / 99 | -58.22801352282732 | Graph and outputs identical; cost unchanged, no Pareto gain |
| `trial_dead_low_sum.py` | Explicitly omit unreachable final sums in cols 3-5 | 1049 / 99 | -58.22801352282732 | Graph and outputs identical because output-reachability already removes these nodes; no gain |
| `trial_col3_reference.py` | Use inherited reference `_add3` on col3 | 1049 / 99 | -58.22801352282732 | No measured gain |
| `trial_col3_first_only.py`, `trial_col3_second_only.py` | Limit specialized compressor to only one col3 operation | 1049 / 99 | Not run: cost identical; neither dominates frozen parent | No improvement |
| `trial_output_bit6_xor.py` | Change one-bit branch threshold at bit6 | 1049 / 99 | Not run: col6 has a two-bit bucket so the branch is unreachable | No improvement |
| `trial_output_bit7_or.py` | Use OR instead of XOR for col7 output sum | 1048 / 99 | -56.596245351976215 | Strict EVM limit **failed** (-57.6); bias 0.18804817868952164, RMSE 0.3571309460589351, max error 1.0625 |
| `trial_native_xor.py` | Use inherited native XOR rather than locally shared AND/OR/XNOR formulation | 1051 / 99 | -57.39889244290775 | Strict EVM limit **failed**; bias 0.23989974499678288, RMSE 0.3256080472239157, max error 0.96875 |

The original special col3 compressor already shares a local Boolean carry expression; proposed exact sharing was already hash-consed. The dead low sums are already unreachable, so eliminating them does not save counted gates. OR in col7 saves one weighted gate but damages rounding-boundary accuracy by 1.6318 dB; its unquantized raw bias decreases while RMSE and maximum error grow. No eligible, verified new Pareto trade-off arose. Exact local synthesis status: **proved equivalent (graph identity)** for the two exact rewrites; new lower-cost exact network: **UNKNOWN / not obtained**, not a SAT-UNSAT finding. No unsupported plugin was requested. Final selection is therefore the **original frozen parent**, not the handoff or an unverified local rewrite.
