import numpy as np,json,math,cv2
rng=np.random.default_rng(11)
meta=json.load(open('roses2.json'));kinds=np.array(meta['kind']);N=len(kinds)
pinks=np.nonzero(kinds=='pink')[0];oranges=np.nonzero((kinds=='orange')|(kinds=='other'))[0]
PH=.5556                                   # photo pixels to page pixels
def spline(P,step=1.0):
    P=np.array(P,float);P=np.vstack([P[0]*2-P[1],P,P[-1]*2-P[-2]]);out=[]
    for i in range(1,len(P)-2):
        p0,p1,p2,p3=P[i-1:i+3]
        for t in np.linspace(0,1,60,endpoint=False):
            out.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    out.append(P[-2]);out=np.array(out)
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(out,axis=0).T))];L=d[-1];s=np.arange(0,L,step)
    return np.stack([np.interp(s,d,out[:,0]),np.interp(s,d,out[:,1])],1),L
# a slowly changing field that keeps pinks and oranges in patches, as on the floor
nz=cv2.resize(rng.standard_normal((12,22)).astype(np.float32),(2560,1440),interpolation=cv2.INTER_CUBIC)
nz=cv2.GaussianBlur(nz,(0,0),25);nz/=nz.std()
def band(P,t0,speed,wprof):
    pts,L=spline(P);n=len(pts)
    tan=np.gradient(pts,axis=0);tan/=np.linalg.norm(tan,axis=1,keepdims=True)+1e-9;nor=np.stack([-tan[:,1],tan[:,0]],1)
    ph1,ph2=rng.uniform(0,6.3,2);out=[];s=0.
    while s<L:
        i=min(n-1,int(s));w=wprof(s,L)*(1+.2*math.sin(s/165+ph1)+.09*math.sin(s/63+ph2))
        cnt=w*2.0/16.
        k=int(cnt)+(rng.random()<cnt%1)
        for _ in range(k):
            u=rng.uniform(-1,1)
            el=1+.16*math.sin(s/31+ph1*3)+.1*math.sin(s/13+ph2)+.07*rng.normal() if u<0 else 1+.16*math.sin(s/37+ph2*3)+.1*math.sin(s/17+ph1)+.07*rng.normal()
            u*=el
            if rng.random()<.05:u*=rng.uniform(1.05,1.22)
            lat=u*w/2;x,y=pts[i]+nor[i]*lat+rng.normal(0,1,2)
            if not(-40<x<2600 and -40<y<1480):continue
            under=rng.random()<.42
            pp=1/(1+math.exp(-1.6*nz[min(1439,max(0,int(y))),min(2559,max(0,int(x)))]))
            spr=int(rng.choice(pinks) if rng.random()<pp*.62+.06 else rng.choice(oranges))
            t=t0+s/speed+abs(u)*1.1+rng.uniform(0,.7)-(.35 if under else 0)
            sc=PH*rng.uniform(1.55,1.95)*(1.1 if under else 1)
            out.append([round(float(x),1),round(float(y),1),spr+(N if under else 0),round(sc,3),round(float(t),2)])
        s+=2.0
    return out
def wp(s,L):return 52+90*min(1,s/520)**1.3-25*max(0,(s-L*.7)/(L*.3))
P=[(2503,1225),(2503,1130),(2502,1030),(2494,940),(2448,885),(2365,860),(2270,846),(2165,815),(2075,755),(2022,665),(2035,565),(2108,478),(2150,382),(2118,276),(2034,196),(1945,140),(1895,62),(1898,-70)]
S=band(P,10,12.5,wp)
# under-layer first at the same moment, then the top
S.sort(key=lambda r:(r[4], 0 if r[2]>=N else 1))
print(len(S),'roses, last at',S[-1][4])
json.dump({'n':N,'stamps':S},open('grow2.json','w'),separators=(',',':'))
