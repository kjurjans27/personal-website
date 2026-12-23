exec(open('g4head.py').read())
# Growth as stop-motion: roses are only ever set down touching roses already there, starting from the real floor piece.
# The edge creeps forward in uneven fingers and fills in behind; mounds thicken later. The pace drifts, never in a set rhythm.
import heapq
from scipy.spatial import cKDTree
hz=cv2.resize(rng.standard_normal((22,38)).astype(np.float32),(2700,1600),interpolation=cv2.INTER_CUBIC)
hz=cv2.GaussianBlur(hz,(0,0),11);hz/=hz.std()
nz=cv2.GaussianBlur(cv2.resize(rng.standard_normal((12,22)).astype(np.float32),(2700,1600),interpolation=cv2.INTER_CUBIC),(0,0),25);nz/=nz.std()
slow=cv2.GaussianBlur(cv2.resize(rng.standard_normal((16,28)).astype(np.float32),(2700,1600),interpolation=cv2.INTER_CUBIC),(0,0),18);slow/=slow.std()
def at(f,x,y):return float(f[min(1599,max(0,int(y)+80)),min(2699,max(0,int(x)+70))])
spots=[]                                   # x, y, s along path, lateral u, layers
for i in range(0,n,2):
    W_=w[i];cnt=W_*2/19.
    for _ in range(int(cnt)+(rng.random()<cnt%1)):
        u=rng.uniform(-1,1);u*=1+.17*math.sin(i/29+ph[3]*(1 if u<0 else 2))+.08*rng.normal()
        x,y=pts[i]+nor[i]*u*W_/2+rng.normal(0,1.2,2)
        h=at(hz,x,y)*1.2+1.4*(1-min(1,abs(u))**2)-.5
        spots.append((x,y,i,u,1+int(np.clip(h*1.4+1.2,0,3))))
S=np.array(spots);print(len(S),'spots')
tree=cKDTree(S[:,:2]);nb=tree.query_ball_point(S[:,:2],r=11)
# Eden growth from the floor piece
order=np.full(len(S),np.inf);heap=[]
for j in np.nonzero(S[:,2]<30)[0]:heapq.heappush(heap,(rng.exponential(30),j))
k=0
while heap:
    p,j=heapq.heappop(heap)
    if order[j]<np.inf:continue
    order[j]=k;k+=1
    for q in nb[j]:
        if order[q]<np.inf:continue
        fwd=S[q,2]-S[j,2]
        stub=math.exp(.9*at(slow,S[q,0],S[q,1]))       # some regions are slow to take
        scale=(18 if fwd>0 else 70 if fwd>-4 else 140)*stub
        heapq.heappush(heap,(k+rng.exponential(scale),q))
print('placed',k)
# events: the first rose at a spot, then the rest of its pile some while later
ev=[]
for j in range(len(S)):
    for L_ in range(int(S[j,4])):
        if 0<L_<int(S[j,4])-1 and rng.random()<.5:continue
        ev.append((order[j]+(0 if L_==0 else rng.exponential(220*L_)+40*L_),j,L_))
ev.sort()
def vis(x,y):return -30<x<2590 and -30<y<1470
# final relief from how the roses actually pile up
Hm=np.zeros((1600,2700),np.float32)
for x,y,_,u,lay in S:
    if vis(x,y):cv2.circle(Hm,(int(x)+70,int(y)+80),7,float(lay),-1,lineType=cv2.LINE_AA) if False else None
for x,y,_,u,lay in S:
    if vis(x,y):Hm[int(y)+80,int(x)+70]+=lay
Hm=cv2.GaussianBlur(Hm,(0,0),7)
H1=cv2.GaussianBlur(Hm,(0,0),4);H2=cv2.GaussianBlur(Hm,(0,0),22)
q=np.percentile(H1[H1>H1.max()*.02],95);H1/=q;H2/=q;print('h norm',q)
gy=cv2.Sobel(H1,cv2.CV_32F,0,1,ksize=5)*1.2;gx=cv2.Sobel(H1,cv2.CV_32F,1,0,ksize=5)*1.2
# the stop-motion clock: frames of uneven length, each setting down an uneven handful, the pace wandering
t=10.0;lr=math.log(120);ld=math.log(.13);out=[];i=0;E=len(ev)
while i<E:
    lr+=rng.normal(0,.22)+.04*(math.log(120)-lr);lr=min(max(lr,math.log(12)),math.log(420))
    ld+=rng.normal(0,.12)+.08*(math.log(.13)-ld);ld=min(max(ld,math.log(.06)),math.log(.3))
    d=math.exp(ld)
    if rng.random()<.025:d+=rng.uniform(.35,1.4)
    m=max(1,rng.poisson(math.exp(lr)*d))
    hidden=all(not vis(S[ev[q][1],0],S[ev[q][1],1]) for q in range(i,min(E,i+m)))
    if hidden:m*=9                                        # while out of view, time passes quickly
    for q in range(i,min(E,i+m)):
        _,j,L_=ev[q];x,y=S[j,0],S[j,1]
        if not vis(x,y):continue
        X,Y=int(x)+70,int(y)+80
        ao=(H1[Y,X]-H2[Y,X]);light=gy[Y,X]*.7+gx[Y,X]*.25
        top=L_==int(S[j,4])-1
        lv=1.6-ao*2.2-light*1.0+(0 if top else 1.2+.4*(int(S[j,4])-1-L_))+rng.normal(0,.35)
        lvl=int(np.clip(round(lv),0,4))
        pp=1/(1+math.exp(-1.6*at(nz,x,y)))
        spr=int(rng.choice(pinks) if rng.random()<pp*.62+.06 else rng.choice(oranges))
        sc=PH*rng.uniform(1.5,1.95)*(1.06 if not top else 1)
        # its shadow on the wall falls further from the taller piles
        hh=min(1.3,max(0,H1[Y,X]));dx,dy=(1+2.5*hh,2+7*hh) if L_==0 else (0,0)
        out.append([int(round(x)),int(round(y)),spr+lvl*NS,int(round(sc*1000)),int(round(t*100)),round(float(dx),1),round(float(dy),1)])
    i+=m;t+=d
print(len(out),'stamps until',round(t),'s')
json.dump({'n':NS,'stamps':out},open('grow4.json','w'),separators=(',',':'))
