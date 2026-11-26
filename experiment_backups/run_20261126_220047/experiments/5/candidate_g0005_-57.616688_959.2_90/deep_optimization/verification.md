# Deep optimization verification — candidate_g0005_0006

Configured external stimulus: `/home/guoliang/multiplier/stimulus.npy` (1,050,624 four-input cases). Full cost computed with `gate_cost.py`; full performance with `eval.py --stimulus-file /home/guoliang/multiplier/stimulus.npy`. The handoff, assigned source, and frozen original parent were identical when inspected. The frozen parent generates 90 genuine pre-compression column slots, uses a custom low-column carry-only compressor and a specialized output ripple with bits 0–5 discarded and bit 18 copied from bit 17.

| Trial | Weighted reachable cost | Slots | Full EVM dB | Bias | RMSE | Max abs error | Disposition |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen parent / heuristic handoff | 960.2 | 90 | -57.61668813404249 | 0.2743692602562858 | 0.3175450484969813 | 0.9765625 | Retain: passes strict -57.6 bound; archive point with lowest slot count |
| Exact local compensation half-adder (`comp_ha.py`) | 959.2 | 90 | -57.61668813404249 | 0.2743692602562858 | 0.3175450484969813 | 0.9765625 | Deliver: lower cost, identical accuracy and slots, nondominated against archive |
| Existing top-row cell instead of local selection (`compressor_col3.py`) | 988.2 | 90 | not run | — | — | — | Reject: strictly higher cost for same exact local Boolean term |
| Column-three sum OR (`col3_sum_or.py`) | 960.2 | 90 | not run | — | — | — | Reject: identical reachable cost, sum unobservable |
| High-output half-adder (`output_xor.py`) | 960.2 | 90 | not run | — | — | — | Reject: identical reachable cost; `_xor` is already an exact half-adder sum realization |
| Remove general specialized `_and` (`no_special_and.py`) | invalid | — | not run | — | — | — | Reject: legacy compensation uses numeric pre-compression node IDs; removal shifts node numbering and raises IndexError |

The exact half-adder trial strictly improves the frozen parent and remains nondominated against the complete archive (its 90 slots are less than all other archive points). Its local interface is `(g_0, g_5)` to `(sum=g_7, carry=g_9)` with the sum feeding `g_8` at column 5 and the carry feeding column 6; both are jointly preserved by `_ha`. Exhaustive 2-input truth-table check establishes `(a|b)&~(a&b) == a^b` for all four assignments, with carry `a&b`. This is a local exact proof, not a whole-circuit proof. Sample-based checks found 0 raw 19-bit output mismatches among 4,089 deterministic subset rows and 0 mismatches among all 1,050,624 configured rows. The trial improves cost by 1.0 with identical EVM and slot count; EVM margin is 0.01668813404249 dB beneath the strict limit. No deletion-layout search was performed in this cleanup stage.

Archive objective vectors inspected: (1067.2,-58.349556,101), (1010.6,-58.183307,93), (965.2,-57.652772,91), (958.2,-57.776113,93), (973.2,-57.852454,92), (970.2,-57.711990,91), (953.2,-57.654024,92), (960.2,-57.616688,90), (996.8,-57.993316,92), (960.2,-57.841586,92), (986.2,-57.900191,92), (972.2,-58.026732,93), (1020.2,-58.291618,99). None dominates (959.2,-57.61668813404249,90) because the archived 90-slot point costs 960.2.
