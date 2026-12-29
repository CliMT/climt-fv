from threshold import *
one=jnp.ones(N)
for dry,Ts in ((1e4,321.1),(1e3,290.2)):
    P=Par(jnp.asarray(dry),jnp.asarray(.1),jnp.asarray(1.2),one); v,(dT,d)=val(Ts,P); print(f"N {N} W {W} dry {dry:g} Ts {Ts}: OLR {float(v):.2f}")
    for k,x in (("dry",dry),("kappa",.1),("tau0",1.2),("rh",one)):
        gr=float(jnp.sum(getattr(d,k)*x)); out=[]
        for f in (.01,.1):
            a,b=(float(val(Ts,P._replace(**{k:jnp.asarray(x*(1+s*f*(1 if k!="rh" else .5)-(f/2 if k=="rh" else 0)))}))[0]) for s in (1,-1)); out.append((a-b)/(2*f*(1 if k!="rh" else .5)))
        print(f"   {k}: gradient {gr:.2f}, from changes of 1 and 10 %: {out[0]:.2f} {out[1]:.2f}  W/m2 per unit of ln",flush=True)
