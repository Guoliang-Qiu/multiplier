from pathlib import Path
p=Path(__file__).parent
s=(p/'parent2_nomux_top_g.py').read_text()
needle='''    @staticmethod
    def _bit'''
for mode in ['ab','ac','bc','min','max']:
 if mode=='ab': chooser='a, b, cin = a, b, cin'
 elif mode=='ac': chooser='a, b, cin = a, cin, b'
 elif mode=='bc': chooser='a, b, cin = b, cin, a'
 elif mode=='min': chooser='a, b, cin = sorted((a,b,cin))'
 else: chooser='a, b, cin = sorted((a,b,cin),reverse=True)'
 method='''    def _fa(self, a, b, cin):
        # Exact tap2 full adder, pair ordering tuned for local gate-cache reuse.
        '''+chooser+'''
        return super()._fa(a, b, cin)

'''
 (p/('fa_order_'+mode+'.py')).write_text(s.replace(needle,method+needle))
