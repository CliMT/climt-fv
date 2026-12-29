import sys; from rates import *
filt,q0=sys.argv[1],float(sys.argv[2]); planet=PLANET
def go(mmday,each,div,drop=None):
    config,_,column,state=over_the_poles(16,20.,levels=8,polar_filter=filt); T=air(state,planet,column).T
    state=from_winds(state.mass,*winds(state,config,planet._replace(omega=0.)),T,(q0*state.mass,),config,planet,column)
    lat,lon=config.latitudes[:,None],config.longitudes[None]
    where=np.exp(-((lat/.4)**2+(np.angle(np.exp(1j*(lon-2)))/.6)**2)); prof=np.array([0,0,.2,.3,.3,.2,0,0])[:,None,None]
    rate=mmday/86400*prof*where; dt=600/div; area=rows_of(config,planet).area
    a=np.array(tot(state,config,column,planet)); gained=np.zeros(4); st=state
    for i in range(6*div):
        s=add(raining(rate,st,config,column,planet)[0],evap(mmday/86400*where*.5,300.,st,config,column,planet))
        true=s
        if drop=="heat rule": s=s._replace(energy=s.energy*0+what(st,config,column)[3].T*0)     # energy that arrives is ignored
        st,rep=sp.step(st,config,planet,column,dt,sources=s,each_stage=each)
        gained+=dt*np.array([(true.mass*area).sum(),(true.water[0]*area).sum(),(true.momentum[0]*area).sum()+rep.torque,(true.energy*area).sum()])
    A=(area*np.ones(config.shape[1:])).sum(); d=np.array(tot(st,config,column,planet))-a-gained
    return d[3]/A/3600, abs(d[:3])/abs(a[:3]), st
base=[go(0,True,d)[0] for d in (1,2,4)]
print(filt,q0,"no rain: gap W/m2 at 600,300,150 s",*("%.2e"%x for x in base))
for mm in (100,500):
    for each in (False,True):
        r=[go(mm,each,d) for d in (1,2,4)]
        print(filt,q0,mm,"mm/day","each stage" if each else "held     ","gap added by rain",*("%.2e"%(x[0]-b) for x,b in zip(r,base)),"rel. mass, water, ang.mom.",*("%.0e"%x for x in r[-1][1]))
print(filt,q0,"control, energy of the rain ignored: %.2e"%(go(100,True,1,"heat rule")[0]-base[0]))
