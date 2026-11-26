"""Eliminate dead masked compensation slots at construction time."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'fusion_drop_g.py').read_text()
variants={
'no_g_slot':src.replace('        columns[4].append(zero)\n',''),
'no_g_no_extra_zero':src.replace('        columns[4].append(zero)\n','').replace('        columns[4].append(zero)\n',''),
}
# Existing positional deletions may become invalid: instead remove the final
# unobservable ZERO slot of the original code with index-sensitive accuracy.
for name,text in variants.items():
 (p/(name+'.py')).write_text(text)
