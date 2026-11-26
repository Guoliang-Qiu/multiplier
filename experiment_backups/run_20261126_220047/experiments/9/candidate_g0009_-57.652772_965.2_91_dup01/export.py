"""Materialize a readable stage-only mutation from a recorded original slot layout."""
import json
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
record=json.loads((root/'manifest.json').read_text())
trial=next(t for t in record['trials'] if t['number']==int(sys.argv[1]))
source=(root/'parent.py').read_text()
start=source.index('    def _product_columns(self, a, b, c, d, zero, one):\n')
end=source.index('\ndef build_circuit():',start)
deletions=sorted(trial['deleted'],reverse=True)
original=source[start:end]
lines=['        # Additional deletion indices refer to original parent pre-compression slots.']
for col,pos in deletions:
    lines += [f'        del columns[{col}][{pos}]']
for col,action in trial['compensation']:
    expression='one' if action[0]=='one' else str(action[1])
    lines += [f'        columns[{col}].append({expression})']
original=original.replace('        return columns\n', '\n'.join(lines)+'\n        return columns\n')
out=root/f'trial_{trial["number"]:03}.py'
out.write_text(source[:start]+original+source[end:])
print(out)
