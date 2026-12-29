import jax, jax.numpy as jnp, numpy as np, time
jax.config.update("jax_enable_x64",True)
from try_ import *
jax_olr=lambda T,p,c: olr(T,p,c)
c=Config(240); t=time.time()
p=par(1e4,humidity=np.ones(240)); pj=jax.tree.map(lambda x:jnp.asarray(x,dtype=float),p)
f=jax.jit(jax.value_and_grad(lambda T,p: olr(T,p,c).sum(),argnums=(0,1)))
T=jnp.asarray([320.]); v,(dT,d)=f(T,pj); print("compile",round(time.time()-t,1),"value diff numpy",float(v)-float(olr(np.array([320.]),p,c)[0]),flush=True)
for name,get,put in (("dry",lambda d:d.dry_mass,lambda s:p._replace(dry_mass=p.dry_mass*s)),("kappa",lambda d:d.grey.kappa_vap,lambda s:p._replace(grey=p.grey._replace(kappa_vap=.1*s))),
   ("tau",lambda d:d.grey.tau_background,lambda s:p._replace(grey=p.grey._replace(tau_background=1.2*s))),("g0",lambda d:d.planet.g0,lambda s:p._replace(planet=p.planet._replace(g0=9.8*s))),("e_ref",lambda d:d.e_ref,lambda s:p._replace(e_ref=3533.*s))):
    base={"dry":1e4,"kappa":.1,"tau":1.2,"g0":9.8,"e_ref":3533.}[name]
    print(name,"grad per ln",round(float(get(d))*base,4),"differences 1e-4/1%/10%",[round(float((olr(np.array([320.]),put(1+h),c)-olr(np.array([320.]),put(1-h),c))[0]/2/h),4) for h in (1e-4,.01,.1)],flush=True)
print("humidity sum",float(d.humidity.sum()),"diff",[float((olr(np.array([320.]),p._replace(humidity=p.humidity*1),c)-olr(np.array([320.]),p._replace(humidity=p.humidity*(1-h)),c))[0]/h) for h in (.01,.1)])
print("dT",float(dT[0]),"diff",float((olr(np.array([320.01]),p,c)-olr(np.array([319.99]),p,c))[0]/.02))
