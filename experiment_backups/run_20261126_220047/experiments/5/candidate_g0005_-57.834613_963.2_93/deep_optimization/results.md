# Local gate-cleanup verification

External workload: `/home/guoliang/multiplier/stimulus.npy`, 1,050,624 samples. Pareto archive inspected: 13 records; its lowest listed cost is 953.2 at 92 slots and -57.6540 dB, and a separate 93-slot entry has 958.2 cost and -57.7761 dB. No local tested offspring met the strict -57.6 dB constraint while improving the trade-off.

| Source/trial | Change | Cost | Slots | EVM dB | Bias | RMSE | Max error |
|---|---|---:|---:|---:|---:|---:|---:|
| frozen parent / delivered | unchanged | 963.2 | 93 | -57.8346126531 | 0.2853194194 | 0.3096771199 | 0.875 |
| trial_factored | replace high Booth digit selector with its original positive/negative form; gate cost screen only | 991.2 | 93 | not evaluated | — | — | — |
| trial_factored (native XOR) | exact local gate change; gate cost screen only | 1005.2 | 93 | not evaluated | — | — | — |
| trial_majority | exact alternative majority cone; gate cost screen only | 963.2 | 93 | not evaluated | — | — | — |
| trial_sort | reverse order of local compressor buckets 4–9 | 950.2 | 93 | -55.3499940964 | 0.2941032469 | 0.4122304297 | 1.125 |
| trial_sort_4 | reverse ordering of bucket 4 only | 950.2 | 93 | -55.6779876788 | 0.3020028380 | 0.3969541694 | 1.125 |
| trial_sort_partial | reverse ordering buckets 4–7; gate cost screen only | 950.2 | 93 | not evaluated | — | — | — |

The reverse-order compressor experiments are local construction-time reorderings with unchanged weighted slots, but not output-equivalence claims: the parent employs approximate carry-only compression for lower columns. Both fully evaluated orderings fail the hard EVM threshold and were rejected. The high-digit and majority trials yielded no cost improvement and were screened out. No deletion-layout search was performed. The parent has four compensation ONE slots in columns 10, 11, 13, 15 and an additional ONE at column 4; the column-4 suppressed contribution occupies an explicit ZERO slot counted in the 93 pre-compression slots. Its compressor drops sums of nonconstant triples in columns 0–4, and has a special low-column approximate sum in column 3.

Final target was restored byte-for-byte from the immutable original parent and its gate_cost.py and full eval.py metrics above independently reverified. Source audit: no `_optimize_boolean_graph`, no completed-DAG replay/reconstruction, and no replacement of `self.nodes` or `self.input_ids`; `self.output_ids` is assigned only within the legitimate `_build_outputs` stage.
