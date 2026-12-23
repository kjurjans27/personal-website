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
