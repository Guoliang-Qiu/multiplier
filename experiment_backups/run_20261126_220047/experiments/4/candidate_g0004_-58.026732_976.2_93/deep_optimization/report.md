# Gate-cleanup verification — candidate_g0004_0005

Sources: frozen `../parent.py`; archive `generations/pareto_archive/archive.json`; sibling `generations/4/candidate_g0004_0002.py` (Booth correction factoring), `generations/4/candidate_g0004_0000.py` (dead column-18 compensation). Wide predecessor `../search_manifest.json` reports 80 trials and retained parent; no deletion-layout search was repeated.

| Construction change | Cost | EVM dB | Slots | Reachable gate delta vs parent | Configured-stimulus verification |
|---|---:|---:|---:|---|---|
| Parent | 980.2 | -58.026732013627964 | 94 | — | full `eval.py` |
| Shared Booth nonzero guard, `correction_factor.py` | 976.2 | -58.026732013627964 | 94 | OR -4 | full `eval.py`; 4096 raw outputs identical |
| Omit output-unreachable col-18 constant, `upper_guard.py` | 980.2 | -58.026732013627964 | 93 | none | full `eval.py` |
| Both, `combined.py` | **976.2** | **-58.026732013627964** | **93** | OR -4; AND/MUX_XOR unchanged | full `eval.py`, **1,050,624/1,050,624 identical raw 19-bit outputs** versus frozen parent |

Guard preconditions: radix-4 digit steps 1/2, `negative = high`, `generated_one = mid XOR low`, `two = ~generated_one & (high XOR mid)`; for the Booth nonzero guard, `generated_one OR two = ~(mid AND low)` when `high=1`. The MUX_XOR correction port e is shared among the row's k=3..8 cells. This is local construction-time factoring, not a post-build rewrite. Original AND=457, OR=408, MUX_XOR=24; final AND=457, OR=404, MUX_XOR=24 (NOT=241). The col-18 constant cannot affect bit 17 because the output bus explicitly repeats bit 17 into bit 18, and carries propagate only toward higher columns. Both motifs are compatible and independently improve different objectives; their combination improves cost and slot count together at unchanged exact outputs and unchanged EVM. Standalone col-18 removal was already known in another lineage; the combined result on this target architecture is the new trade-off. Full-stimulus equality is empirical, not a formal equivalence proof.

Archive comparison: the archive parent objective is (980.2, -58.026732013627964, 94), strictly dominated by final (976.2, -58.026732013627964, 93). Among the 14 existing archive triples, none dominates final: the lower-cost points all have worse EVM; the more negative-EVM points all cost more. Final EVM is strictly below the runtime -57.6 dB threshold. The unrelated col-4 consolidation from `candidate_g0004_0000.py` is already a previously screened approximation in the wide search and was not repeated; the `candidate_g0004_0002.py` numeric-ID compensation is brittle and requires different column layout, so was rejected as incompatible. Complete staged construction and existing tap2 adders/cache preserved.

Commands: `python gate_cost.py <candidate>` and `python eval.py <candidate> --stimulus-file /home/guoliang/multiplier/stimulus.npy` on each trial; full raw-output cross-check on the same NPY. All evaluations completed synchronously.
