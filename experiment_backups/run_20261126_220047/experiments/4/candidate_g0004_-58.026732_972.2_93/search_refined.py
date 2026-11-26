"""Second deterministic actual-circuit refinement; same fixed stimulus and budget."""
import time
start = time.monotonic()
deadline = start + 30*60
from pathlib import Path
base = Path(__file__).resolve().parent
source = (base/'search.py').read_text()
# Reuse the tested layout, packed semantic observations and candidate renderer;
# isolate this run's trials and metrics from the exploratory wide sweep.
source = source[:source.index('slots=sorted(slotmap)')]
source = source.replace("TRIALS = HERE / 'trials'", "TRIALS = HERE / 'trials_refined'")
source = source.replace("HERE/'manifest.json'", "HERE/'manifest_refined.json'")
source = source.replace('start = time.monotonic()\ndeadline = start + 30 * 60', 'start = OUTER_START\ndeadline = OUTER_DEADLINE')
namespace = {'__file__':str(base/'search.py'), 'OUTER_START':start, 'OUTER_DEADLINE':deadline}
exec(compile(source,str(base/'search.py'),'exec'),namespace)
globals().update(namespace)
# Evaluate all individual deletions without proxy filtering. Different partial
# product positions interact with the approximate compressor and must be measured.
ranked_slots=sorted(slotmap, key=lambda s:(s[0],s[1]))
scored=[]
for slot in ranked_slots:
    if time.monotonic()+8>=deadline or len(manifest['trials'])>=MAX_TRIALS:break
    entry=trial((slot,),(),{'arithmetic_proxy':proxy((slot,),())})
    if entry and 'screen_evm_db' in entry:scored.append((entry['screen_evm_db'],slot))
scored.sort()
print('best uncorrected',scored[:15],flush=True)
# Beam search over actual measured circuit results, rather than assuming the
# non-arithmetic majority/OR compressor is an exact weighted adder.
for evm,slot in scored[:5]:
    if time.monotonic()+8>=deadline:break
    for other in ranked_slots:
        if len(manifest['trials'])>=MAX_TRIALS or time.monotonic()+8>=deadline:break
        if other==slot or other[0]>9:continue
        # Only diverse, low-cost local correction actions or second removals.
        if other[0] < slot[0]-2 or other[0]>slot[0]+2:continue
        deletion=tuple(sorted((slot,other)))
        trial(deletion,(),{'arithmetic_proxy':proxy(deletion,())})
        if len(manifest['trials'])>=MAX_TRIALS:break
shortlist=sorted((e for e in manifest['trials'] if e.get('validation_evm_db',100)<-57.55 and e.get('gate_cost',10000)<980.2),key=lambda e:(e['gate_cost'],e['validation_evm_db']))[:8]
manifest['shortlist']=[e['path'] for e in shortlist]
manifest['search_elapsed_seconds']=time.monotonic()-start
(base/'manifest_refined.json').write_text(json.dumps(manifest,indent=2))
print('REFINED',len(manifest['trials']),'SHORTLIST',len(shortlist),flush=True)
