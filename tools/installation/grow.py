import numpy as np,json,math
rng=np.random.default_rng(21)
R=json.load(open('roses.json'))['radius'];R=np.array(R)
def spline(P,step=2.0):
    P=np.array(P,float);P=np.vstack([P[0]*2-P[1],P,P[-1]*2-P[-2]]);out=[]
    for i in range(1,len(P)-2):
        p0,p1,p2,p3=P[i-1:i+3]
        for t in np.linspace(0,1,40,endpoint=False):
            out.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    out.append(P[-2]);out=np.array(out)
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(out,axis=0).T))];L=d[-1];s=np.arange(0,L,step)
    return np.stack([np.interp(s,d,out[:,0]),np.interp(s,d,out[:,1])],1),L
stamps=[]
def pick(target):
    ok=np.nonzero(np.abs(R-target)<=max(3,target*.35))[0]
    if len(ok)==0:ok=[int(np.argmin(np.abs(R-target)))]
    return int(rng.choice(ok))
def tendril(P,t0,w0,wt=5,speed=16,branches=True,depth=0):
    pts,L=spline(P);n=len(pts)
    tan=np.gradient(pts,axis=0);tan/=np.linalg.norm(tan,axis=1,keepdims=True)+1e-9;nor=np.stack([-tan[:,1],tan[:,0]],1)
    s=0.;ph=rng.uniform(0,6.3)
    while s<L:
        i=min(n-1,int(s/2));u=s/L
        w=wt+(w0-wt)*(1-u)**.9*(1+.28*math.sin(s/150+ph)+.12*math.sin(s/61+ph*2))
        k=max(1,int(w/9))
        for _ in range(k):
            lat=float(np.clip(rng.normal(0,.42),-1.1,1.1))*w/2
            r=float(np.clip(w*rng.uniform(.25,.55),6,21)) if abs(lat)<w*.35 else float(np.clip(w*rng.uniform(.15,.35),6,12))
            x,y=pts[i]+nor[i]*lat+rng.normal(0,1.5,2)
            t=t0+s/speed+abs(lat)/max(w,1)*2.5+rng.uniform(0,.5)
            stamps.append((round(float(x),1),round(float(y),1),pick(r),round(float(rng.uniform(.8,1.1)),2),round(float(rng.uniform(0,6.28)),2),round(float(t),2)))
        if branches and depth<1 and s>L*.12 and s<L*.85 and rng.random()<.004:
            side=rng.choice([-1,1]);a0=math.atan2(tan[i,1],tan[i,0])+side*rng.uniform(.7,1.2)
            ln=rng.uniform(60,170);q=[pts[i]];cur=pts[i].copy();a=a0
            for j in range(4):
                a+= -side*rng.uniform(.2,.5);cur=cur+np.array([math.cos(a),math.sin(a)])*ln/4;q.append(cur.copy())
            tendril(q,t0+s/speed+1.5,max(10,w*.45),4,speed*.7,False,depth+1)
        s+=max(3,w/7)
# the stray roses that have come loose: a few dots ahead of each tendril
T=10
tendril([(1990,1178),(1972,1020),(2025,880),(2068,760),(2030,600),(2010,470),(2070,330),(2095,200),(2060,80)],T,66)
tendril([(1232,1095),(1150,1010),(1060,955),(995,860),(990,720),(950,560),(925,430),(955,300),(930,170)],T+1.5,58)
tendril([(1458,1010),(1565,1002),(1665,992),(1735,935),(1758,810),(1742,670)],T+6,36,speed=12)
tendril([(2508,1192),(2504,1060),(2496,950),(2462,860),(2380,815),(2290,790),(2230,730),(2212,610),(2230,480),(2195,350),(2205,200),(2225,60),(2215,-30)],T+9,32,speed=17)
# a few loose single roses just beyond each tendril's edge, landing as it passes
stamps.sort(key=lambda s:s[5])
print(len(stamps),'stamps; last at',stamps[-1][5])
json.dump({'w':2560,'h':1440,'stamps':stamps},open('grow.json','w'),separators=(',',':'))
