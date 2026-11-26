# Local construction-time transfer and verification

Frozen parent and archived generation-0 SHA `61fe297...`: **(980.2, -58.026732013627964 dB, 94 slots)**. Metrics ordered (reachable weighted cost, EVM dB, honest pre-compression slots). All full EVM tests used `eval.py --stimulus-file /home/guoliang/multiplier/stimulus.npy`, 1,050,624 vectors; full costs used `gate_cost.py`.

| Structural delta / source | Cost | EVM dB | Slots | Notes |
|---|---:|---:|---:|---|
| Parent (`parent.py`), archived generation-0 SHA `61fe297...` | 980.2 | -58.026732013627964 | 94 | frozen baseline |
| Archived generation-1 SHA `3bb0e8...` | 953.2 | -57.65402447296011 | 92 | different approximation/deletion layout; its report measured isolated common-selector factoring -8 cost with equal EVM/slots |
| Archived generation-0 SHA `0c9538...` | 958.2 | -57.77611271366918 | 93 | different approximation layout; its trial report measured simplified Booth guard -4 cost with equal EVM/slots |
| `correction.py`: Booth guard only | 976.2 | -58.026732013627964 | 94 | -4 cost, same full EVM, sample raw equal |
| `correction_dead18.py`: guard plus unreachable constant omission | 976.2 | identical raw outputs on subset | 93 | -4 cost, -1 slot |
| `factor.py`: local factoring only | 972.2 | identical raw outputs on subset | 94 | -8 cost |
| `combined.py`: factoring + Booth guard + dead constant | **972.2** | **-58.026732013627964** | **93** | -8 cost, -1 slot; complete circuit eval verified |

Preconditions and interaction: Booth guard rewrite is restricted to steps 1 and 2, where high-bit `negative` implies `one|two = ~(mid&low)`. Factoring matches only two immediate opposite-kind gates with a shared input at gate allocation, not an already-constructed graph. Column-18 ONE is unobservable: output bit 18 copies bit 17, and carries cannot propagate backward. Factoring and Booth guard overlap: their combined weighted cost equals factoring alone; column-18 omission saves a real pre-compression slot but no reachable gates. Changes preserve the target's separate product, compression and output stages, approximation and compensation elsewhere. No deletion-layout search or whole-circuit optimizer was performed. All subset comparisons used `stimulus.npy[::256]` (4,105 cases) and yielded zero raw mismatches; not a formal proof. Full-workload raw comparison: **zero mismatches on all 1,050,624 configured samples**, frozen parent versus combined candidate (sample-based evidence, not formal equivalence). No new numeric gate IDs; no incompatible archive layout transferred.

The combined trade-off strictly dominates the frozen parent and is not dominated by any of the 14 records in `generations/pareto_archive/archive.json` (checked across all three objectives); EVM < -57.6 dB. Every claimed cost is output-reachable and weighted, with MUX_XOR retained at 4.8.
