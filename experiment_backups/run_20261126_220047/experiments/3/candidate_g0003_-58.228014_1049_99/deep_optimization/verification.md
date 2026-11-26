# Local gate-cleanup verification

Workload: `/home/guoliang/multiplier/stimulus.npy` (1,050,624 cases); all values below use the unmodified `gate_cost.py` and `eval.py --stimulus-file` unless noted. Objective ordering: weighted gate cost, EVM dB, pre-compression weighted slots. Cost includes only output-reachable gates; slots include constants and repetitions.

| construction | cost | EVM dB | slots | MAE | RMSE | maximum error | error rate | raw bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immutable parent | 1063 | -58.291617784559755 | 100 | .25293081034461423 | .2938047836767546 | .671875 | .9884830348440545 | .26568061427066203 |
| heuristic handoff (assigned target) | 1049 | -58.22801352282732 | 99 | .25420432434676915 | .295964127747772 | .7265625 | .9884830348440545 | .2813603436505353 |
| OR instead of col-3 compressor XOR | 1049 | -58.22801352282732 | 99 | .25420432434676915 | .295964127747772 | .7265625 | .9884830348440545 | .2813603436505353 |
| exact XOR at final output col 6 | 1049 | -58.22801352282732 | 99 | .25420432434676915 | .295964127747772 | .7265625 | .9884830348440545 | .2813603436505353 |
| approximate output OR at col 7 | 1048 | -56.596245351976215 | 99 | .29407997205708225 | .3571309460589351 | 1.0625 | .9890855339303118 | .18804817868952164 |
| disjoint-minterm XOR override | 1054 | -57.59503047821708 | 99 | .267948522437618 | .31833781271527944 | .859375 | .9884830348440545 | .27796712209839103 |
| native XOR for Booth selectors | 1049 | -58.00405047830292 | 99 | .25884003667106403 | .30369471058580255 | .8515625 | .9884830348440545 | .2814312538905451 |
| native XOR for Booth multiplicand bits | 1039 | -57.365922593752565 | 99 | .2734380874485068 | .32684633700752574 | .9765625 | .9884830348440545 | .2977534585993657 |
| remove final output carry col 6 | 1042 | -51.84075618332173 | 99 | .4408387673063817 | .617450210012026 | 1.7265625 | .9896889848318714 | .4681398194668121 |

Additional complete measurements: restoring either/both col-3 exact compressor variants: 1049, -58.22801352282732, 99; simplified compressor carry at col 4: 1051, -57.075775044121826, 99; col 5: 1053, -54.13408536122387, 99; col 6: 1059, -48.12901355055335, 99; col 7: 1061, -41.244228335117405, 99; omit final carry at col 3/4/5: each 1049, -58.22801352282732, 99. Five Booth-only inherited local absorption probes each gave unchanged weighted cost 1049 and slots 99, so they were not promoted to full evaluation. The exact-compressor trial's full raw output agreed with the frozen heuristic handoff on all configured samples; this is a sample-based comparison, not formal equivalence. Parent and handoff raw outputs are stored as `parent_raw.npy` and `handoff_raw.npy` here.

Hypothesis tested: existing generated Booth selector inversions or local compressor/output carry signals could reduce cost using alternative exact local gate covers or a selective low-column approximation; complete results either did not save cost, changed the approximation adversely, or failed the strict EVM limit. No new trial was retained. The heuristic handoff already improves parent gate cost by 14 and reduces the honest weighted slots by 1, while trading EVM from -58.291617784559755 to -58.22801352282732. It satisfies strict EVM < -57.6 dB. Against the 13-record current Pareto archive, no record dominates its (1049, -58.22801352282732, 99) objectives: archive's -58.291617784559755 record costs 1057 with 100 slots, and the cheaper records have worse EVM. The assigned handoff is therefore the retained eligible trade-off. No whole-circuit reconstruction or post-build Boolean optimizer was introduced.
