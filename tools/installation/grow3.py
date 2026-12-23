# The roses' second journey: from the end of the floor piece, off the right edge and back, behind the right pillar,
# near the painting, off the top, down again, behind the left pillar and out across the floor off the left edge.
# Growth spreads like mould from scattered starting points, in fits and starts; mounds build up in layers.
import numpy as np,json,math,cv2
rng=np.random.default_rng(5)
meta=json.load(open('roses2.json'));kinds=np.array(meta['kind'])
NS=240                                     # roses used, each in 5 shades
pinks=[i for i in range(NS) if kinds[i]=='pink'];oranges=[i for i in range(NS) if kinds[i]!='pink']
SHADES=[1.08,1.0,.82,.64,.47]
PH=.5556
def spline(P,step=1.0):
    P=np.array(P,float);P=np.vstack([P[0]*2-P[1],P,P[-1]*2-P[-2]]);out=[]
    for i in range(1,len(P)-2):
        p0,p1,p2,p3=P[i-1:i+3]
        for t in np.linspace(0,1,80,endpoint=False):
            out.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    out.append(P[-2]);out=np.array(out)
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(out,axis=0).T))];L=d[-1];s=np.arange(0,L,step)
    return np.stack([np.interp(s,d,out[:,0]),np.interp(s,d,out[:,1])],1),L
P=[(2505,1222),(2512,1150),(2548,1075),(2620,1010),(2720,950),          # off the right edge
   (2745,850),(2690,760),(2575,712),(2440,690),(2320,700),(2200,735),   # back in, behind the right pillar
   (2060,790),(1925,800),(1815,745),(1790,630),(1830,505),(1940,420),(2060,330),(2110,215),(2070,90),(2020,-40),  # near the painting, up and off the top
   (1800,-170),(1350,-230),(1000,-150),                                 # unseen
   (935,-30),(950,110),(910,240),(860,350),(790,450),                   # down again, into the left pillar
   (700,640),(660,860),(640,1050),(600,1150),(520,1190),                # behind it
   (420,1225),(290,1275),(150,1318),(0,1352),(-160,1385)]               # across the floor and away
pts,L=spline(P);n=len(pts)
tan=np.gradient(pts,axis=0);tan/=np.linalg.norm(tan,axis=1,keepdims=True)+1e-9;nor=np.stack([-tan[:,1],tan[:,0]],1)
def on(x,y,m=60):return -m<x<2560+m and -m<y<1440+m
vis=np.array([on(*p,90) for p in pts])
# width: thinning and swelling like the floor piece
ph=rng.uniform(0,6.3,4);sarr=np.arange(n)
w=(.62+.30*np.sin(sarr/260+ph[0])+.18*np.sin(sarr/97+ph[1])+.09*np.sin(sarr/41+ph[2]))
w=np.clip(w,.2,1.25)*125
floor=pts[:,1]>1165;w[floor]*=1.35                                     # spread out on the floor
w[:60]=np.linspace(70,w[60],60)                                         # leaves the pool as wide as its end
near=np.hypot(np.clip(np.maximum(1076-pts[:,0],pts[:,0]-1670),0,None),np.clip(np.maximum(150-pts[:,1],pts[:,1]-946),0,None))
w=np.minimum(w,np.maximum(26,(near-22)*2))                              # never touching the painting
w=cv2.GaussianBlur(w.astype(np.float32)[None],(0,0),sigmaX=12,sigmaY=.1)[0]
# pace along the path: stretches of slow and fast growth; unseen stretches pass more quickly
v=np.zeros(n);i=0
while i<n:
    seg=int(rng.uniform(140,320));v[i:i+seg]=rng.choice([8,12,18,26,38,52],p=[.12,.2,.24,.2,.14,.1]);i+=seg
v[~vis]=90;v=cv2.GaussianBlur(v.astype(np.float32)[None],(0,0),sigmaX=25,sigmaY=.1)[0]
arrive=np.r_[0,np.cumsum(1/v[:-1])]
# colonies: scattered seeds, roughly in order along the path but some far ahead, each spreading at its own speed
cols=[];s=0
while s<n-1:
    s+=int(rng.uniform(22,70))
    if s>=n:break
    if not vis[s]:continue
    lat=rng.uniform(-.45,.45)*w[s];c=pts[s]+nor[s]*lat
    t=arrive[s]+rng.normal(0,4)-(rng.uniform(6,22) if rng.random()<.25 else 0)
    cols.append((c[0],c[1],max(0,t),rng.uniform(2.5,7)))
C=np.array(cols)
# relief: mounds and hollows, so shadows gather between peaks
hz=cv2.resize(rng.standard_normal((22,38)).astype(np.float32),(2700,1600),interpolation=cv2.INTER_CUBIC)
hz=cv2.GaussianBlur(hz,(0,0),11);hz/=hz.std();hz=np.sign(hz)*np.abs(hz)**.7
nz=cv2.GaussianBlur(cv2.resize(rng.standard_normal((12,22)).astype(np.float32),(2700,1600),interpolation=cv2.INTER_CUBIC),(0,0),25);nz/=nz.std()
def at(f,x,y):return float(f[min(1599,max(0,int(y)+80)),min(2699,max(0,int(x)+70))])
st=[]
for i in range(0,n,2):
    if not vis[i]:continue
    W_=w[i];cnt=W_*2/19.
    for _ in range(int(cnt)+(rng.random()<cnt%1)):
        u=rng.uniform(-1,1)
        u*=1+.17*math.sin(i/29+ph[3]*(1 if u<0 else 2))+.08*rng.normal()
        x,y=pts[i]+nor[i]*u*W_/2+rng.normal(0,1.2,2)
        if not on(x,y,20):continue
        h=at(hz,x,y)*1.2+1.4*(1-min(1,abs(u))**2)-.5     # higher at the middle and on the mounds
        lit=(at(hz,x,y-7)-at(hz,x,y+7))*-1.6+at(hz,x,y)*.55+(-.5 if abs(u)>.8 else 0)   # facing the light above, or turned away
        layers=1+int(np.clip(h*1.4+1.2,0,3))
        d=np.hypot(C[:,0]-x,C[:,1]-y);ok=d<320
        t=np.min(C[ok,2]+d[ok]/C[ok,3]) if ok.any() else arrive[i]
        pp=1/(1+math.exp(-1.6*at(nz,x,y)))
        for k in range(layers):
            if k<layers-1 and rng.random()<.45:continue
            top=k==layers-1
            # shade: deeper layers darker; tops of mounds catch the light, hollows stay dark
            lvl=min(4,4-k+1) if not top else int(np.clip(round(1.6-lit*1.5),0,4))
            spr=int(rng.choice(pinks) if rng.random()<pp*.62+.06 else rng.choice(oranges))
            sc=PH*rng.uniform(1.5,1.95)*(1.06 if k<layers-1 else 1)
            tt=10+t+k*rng.uniform(.8,3.2)+rng.uniform(0,.9)
            st.append([int(round(x)),int(round(y)),spr+lvl*NS,int(round(sc*1000)),int(round(tt*10))])
st.sort(key=lambda r:(r[4],-(r[2]//NS)))
print(len(st),'stamps, until',st[-1][4]/10,'s; colonies',len(C))
json.dump({'n':NS,'stamps':st},open('grow3.json','w'),separators=(',',':'))
