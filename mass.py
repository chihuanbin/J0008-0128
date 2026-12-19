"""Force 1.67 solar masses at a fixed dark mass of 2 and stress the absolute fit."""
from analysis import *
ex=Experiment()
p,r,m,b,sol=ex.fit()
p[-1]=1.67
p,r,m,b,sol=ex.fit(x=p,free=6)
inn=(80.,0.,0.,0.,1.,0.)
q,d,nu,h,fit=ex.fit(inn,p,m,6)
assert sol.success and fit.success
a=dict(point=frow(p,b)|metrics(ex,r),match=frow(q,h)|metrics(ex,r+d),D=sq(d)**.5,power=power(sq(d)**.5))
print(a)
(R/'fixed_mass.json').write_text(json.dumps(a,indent=2,default=float))
