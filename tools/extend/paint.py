import numpy as np, cv2, json, base64, sys
from scipy.spatial import cKDTree
from scipy import ndimage as ni
from synth import P,w,h
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 11)
INF=1e9
def noise(shape,s):
    n=cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32),(0,0),s);return n/(n.std()+1e-6)
def wander(n,step):
    k=max(3,int(n/step)+3);return np.interp(np.arange(n),np.linspace(0,n-1,k),rng.uniform(-1,1,k))
def weave(shape):
    """the threads of the canvas, as high (0) and low (1) points"""
    y,x=np.mgrid[:shape[0],:shape[1]].astype(np.float32);p=4.6
    x=x+noise(shape,9)*.8;y=y+noise(shape,9)*.8
    v=.5+.25*np.cos(2*np.pi*x/p)*np.sign(np.cos(np.pi*y/p))+.25*np.cos(2*np.pi*y/p);return np.clip(v+noise(shape,1)*.12,0,1)
def smooth(pts,n=14):
    pts=np.array(pts,float);q=np.vstack([2*pts[0]-pts[1],pts,2*pts[-1]-pts[-2]]);o=[]
    for i in range(1,len(q)-2):
        a,b,c,d=q[i-1:i+3]
        for t in np.linspace(0,1,n,endpoint=False):o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.array(o+[pts[-1]])
def resample(p,step=1.):
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];u=np.arange(0,s[-1],step);return np.c_[np.interp(u,s,p[:,0]),np.interp(u,s,p[:,1])]
def brush(M,path,width,t0,dur,wv,load=1.,ragged=1.,S=None):
    """Lay one stroke into the arrival map M: when the paint reaches each point. Returns when the brush lifts."""
    p=resample(np.array(path,float));n=len(p);tr=cKDTree(p);H,W=M.shape
    yy,xx=np.mgrid[:H,:W];b=width*.75+6;x0,y0=np.maximum(p.min(0)-b,0).astype(int);x1,y1=np.minimum(p.max(0).astype(int)+int(b)+1,[W,H])
    q=np.c_[xx[y0:y1,x0:x1].ravel(),yy[y0:y1,x0:x1].ravel()];d,i=tr.query(q);g=np.gradient(p,axis=0);g/=np.hypot(*g.T)[:,None]+1e-6
    o=(q[:,0]-p[i,0])*-g[i,1]+(q[:,1]-p[i,1])*g[i,0];al=(q[:,0]-p[i,0])*g[i,0]+(q[:,1]-p[i,1])*g[i,1];s=i+al
    # the hand: it leans in, sticks, gives, and slows as the paint runs out
    u=np.arange(n)/n;v=.35+.65*np.sin(np.pi*np.clip(u*.9+.1,0,1))**.6;v*=1+.38*wander(n,46)+.22*wander(n,15);v=np.clip(v,.16,None);T=np.cumsum(1/v);T=T/T[-1]*dur
    # bristles: tufts that trail, and run dry one after another
    nb=96;k=np.clip(((o/width+.5)*nb),0,nb-1);tuft=np.interp(np.arange(nb),np.linspace(0,nb-1,15),rng.uniform(0,1,15))*.65+rng.uniform(0,1,nb)*.35
    lag=tuft[k.astype(int)]*width*.42*ragged;dry=(1.04+.16*load-.34*tuft*ragged+rng.uniform(-.05,.05,nb))[k.astype(int)]
    press=np.clip(np.minimum(1,(s+width*.2)/(width*.45)),0,1);half=width/2*(.62+.38*press)*(1+.07*np.interp(s,np.arange(n),wander(n,24))+.05*np.sign(o)*np.interp(s,np.arange(n),wander(n,60)))
    uu=s/n
    # what it catches on: the threads, the streaks of its own bristles, and the unevenness of the ground
    stk=cv2.GaussianBlur(rng.standard_normal((nb,n//3+4)).astype(np.float32),(0,0),sigmaX=9,sigmaY=.9);stk/=stk.std()
    wq=np.clip(.42*wv[y0:y1,x0:x1].ravel()+.29+.17*stk[k.astype(int),np.clip(s/3,0,n//3).astype(int)]+.13*noise((y1-y0,x1-x0),2.2).ravel(),0,1)
    start=-width*.28*(1-(2*o/width)**2)-tuft[k.astype(int)]*5
    on=(np.abs(o)<half-(tuft[k.astype(int)]-.5)*3.5*ragged)&(s>start)&(uu<dry)
    # near its end, or at its sides, the brush only touches the raised threads
    thin=np.clip((uu-(dry-.16))/.16,0,1)+np.clip((np.abs(o)-half+3.5)/3.5,0,1)*.6;on&=wq<1.12-.85*thin
    t=t0+np.interp(np.clip(s+lag,0,n-1),np.arange(n),T)+wq*.34+.05*np.abs(o)/width
    if S is not None:
        # tone left by each bristle, heavier where the stroke begins and at its sides
        v_=.75*stk[k.astype(int),np.clip(s/3,0,n//3).astype(int)]+1.1*(.5-tuft[k.astype(int)])-.9*np.clip((np.abs(o)-half+5)/5,0,1)
        c_=S[y0:y1,x0:x1].ravel();nw=on;S[y0:y1,x0:x1]=np.where(nw,c_*.35*(M[y0:y1,x0:x1].ravel()<INF)+v_,c_).reshape(y1-y0,x1-x0)
    m=M[y0:y1,x0:x1].ravel();m=np.where(on,np.minimum(m,t),m);M[y0:y1,x0:x1]=m.reshape(y1-y0,x1-x0);return t0+dur
def fill(M,core,delay=.25):
    """tiny misses inside the shape close up as the paint around them spreads"""
    miss=(M>=INF)&core;i=ni.distance_transform_edt(M>=INF,return_indices=True)[1];M[miss]=M[tuple(i[:,miss])]+delay;return M
def underpaint(F,ang=0,L=46):
    k=np.zeros((L,L),np.float32);cv2.line(k,(0,int(L/2-np.tan(np.deg2rad(ang))*L/2)),(L-1,int(L/2+np.tan(np.deg2rad(ang))*L/2)),1,3);k/=k.sum()
    f=F.astype(np.float32);b=cv2.filter2D(cv2.GaussianBlur(f,(0,0),3),-1,k,borderType=cv2.BORDER_REFLECT)
    streak=cv2.filter2D(noise(F.shape[:2],.8),-1,k);streak/=streak.std();fine=f-cv2.GaussianBlur(f,(0,0),1.6);return np.clip(b+streak[...,None]*6+(.5-weave(F.shape[:2]))[...,None]*13+fine*.6,0,255)
SC=.8
def cut(shape,pts):
    """a clean edge, the way one colour is cut in against another, wavering only as much as a steady hand does"""
    K=8;m=np.zeros((shape[0]*4,shape[1]*4),np.uint8);cv2.fillPoly(m,[np.round(np.array(pts)*4*(1<<K)).astype(np.int32)],255,cv2.LINE_AA,K);return cv2.resize(m,(shape[1],shape[0]),interpolation=cv2.INTER_AREA)
def pack(name,F,G,tG,tF,edge_,rect,total):
    enc=lambda im,q:'data:image/webp;base64,'+base64.b64encode(cv2.imencode('.webp',im,[cv2.IMWRITE_WEBP_QUALITY,q])[1].tobytes()).decode()
    H,W=tG.shape;s=(round(W*SC),round(H*SC));r=lambda a:cv2.resize(np.clip(a,0,255).astype(np.uint8),s,interpolation=cv2.INTER_AREA)
    n=lambda a:cv2.resize(a.astype(np.float32),s,interpolation=cv2.INTER_NEAREST);m=np.zeros((s[1],s[0],3),np.uint8)
    for c,a in((2,n(tG)),(1,n(tF))):m[...,c]=np.where(a>=INF/2,255,np.clip(np.round(a/total*250),0,250))
    m[...,0]=r(edge_)
    png='data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',m,[cv2.IMWRITE_PNG_COMPRESSION,9])[1].tobytes()).decode()
    o={'rect':rect,'paint':enc(r(F),88),'under':enc(r(G),80),'when':png,'time':total};print(name,s,{k:len(v) for k,v in o.items() if isinstance(v,str)});return o
def show(F,G,tG,tF,edge_,t,bg):
    ss=lambda a:np.clip(a,0,1)**2*(3-2*np.clip(a,0,1));a=ss((t-tG)/.06+.5)[...,None]*(edge_/255.)[...,None];f=ss((t-tF)/.1+.5)[...,None];last=np.minimum(t-tG,np.where(tF<t,t-tF,99));wet=np.where(last>0,.1*np.exp(-np.maximum(last,0)/.35),0)[...,None]
    c=(G*(1-f)+F*f)*(1-wet);return bg*(1-a)+c*a

# ---------------------------------------------------------------- the top
top=cv2.imread('top.png');up=top.shape[0];x0=int(.2*w);W=top.shape[1];sx=lambda u:u*w-x0;seam=sx(.602)
J=json.load(open('fountain-shape.json'))
rim=np.array([[sx(a),up+b*h] for a,b in J[0]['points'][:-1]]+[[sx(a),up+b*h] for a,b in J[1]['points'][2:]]);rim=smooth(rim,10)
r_=ni.gaussian_filter1d(rim,9,axis=0,mode='nearest');k_=np.minimum(1,np.minimum(np.arange(len(rim)),len(rim)-1-np.arange(len(rim)))/24)[:,None];rim=rim*(1-k_)+r_*k_
xs=np.arange(W);ry=np.interp(xs,rim[:,0],rim[:,1],left=up,right=up)
at=lambda f,a,b,wob=3:[(x,up-((up-np.interp(x,xs,ry))*f*.45+min(f*(up-ry.min()),up-np.interp(x,xs,ry))*.55)+rng.uniform(-wob,wob)) for x in np.linspace(a,b,7)]
hand=rim.copy();nn=len(hand);hand[:,1]+=.9*np.convolve(rng.standard_normal(nn),np.ones(7)/7,'same')*np.minimum(1,np.minimum(np.arange(nn),nn-1-np.arange(nn))/6)
eT=cut((up,W),np.vstack([hand,[[hand[-1,0],up+4],[hand[0,0],up+4]]]));core=eT>0
wv=weave((up,W));tG=np.full((up,W),INF);tF=np.full((up,W),INF)
tall=up-ry.min();lx=lambda f:float(xs[np.argmax(up-ry>=tall*f)]);rx=lambda f:float(W-1-np.argmax((up-ry)[::-1]>=tall*f));l0=rim[0,0]
rest=lambda:rng.uniform(.12,.34)
r1=rim[-1,0];hgt=lambda x:up-np.interp(x,xs,ry)
# 1. One thin blue wash over the whole shape, from left to right: the brush climbs to the edge, turns along it so that it draws the
#    outline, and comes back down, again and again
D=np.full((up,W),INF);S=np.zeros((up,W),np.float32);t=0.;x=l0+4;pts=[(x,up-2)];legs=0;strokes=[];upw=True
while x<r1-6:
    if upw:
        a=x+rng.uniform(16,26);run=rng.uniform(34,58);hh=lambda q:up-max(4,hgt(min(q,r1-2))-23)
        pts+=[((x+a)/2-3,(up+hh(a))/2+rng.uniform(-6,6)),(a,hh(a)),(a+run*.55,hh(a+run*.55)),(a+run,hh(a+run))];x=a+run
    else:
        a=x+rng.uniform(-14,2);run=rng.uniform(30,46);pts+=[((x+a)/2+4,(up+up-max(4,hgt(x)-23))/2+rng.uniform(-6,6)),(a,up-9),(a+run*.6,up-6)];x=a+run
    upw=not upw;legs+=1
    if legs%4==3 or x>=r1-6:strokes.append(pts);pts=[(pts[-1][0]-12,pts[-1][1])]
for k_,q in enumerate(strokes):
    q=smooth(q);n_=np.hypot(*np.diff(q,axis=0).T).sum();t=brush(D,q,62,t,n_/250,wv,load=1.5,ragged=.8,S=S)+rng.uniform(.02,.2)
D=fill(D,core,.12);tG=D.copy();twash=t
F=top.astype(np.float32)
edge=seam+cv2.resize(wander(up,40)[:,None].astype(np.float32),(1,up))[:,0]*2.2+cv2.resize(wander(up,13)[:,None].astype(np.float32),(1,up))[:,0]*1.1;side=xs[None]<edge[:,None]
# what the wash looks like: the ground beneath the dots, deepening a little towards the water
B=F.astype(np.uint8);lum=cv2.cvtColor(B,cv2.COLOR_BGR2GRAY).astype(np.float32)
sel=lum-cv2.GaussianBlur(lum,(0,0),14);wt=np.clip((sel-2)/14,0,1)[...,None]**1.5+1e-3;gr=cv2.GaussianBlur(F*wt,(0,0),7)/cv2.GaussianBlur(np.repeat(wt,3,2).astype(np.float32),(0,0),7)
sm=int(seam);g_=gr.copy();g_[:,sm-4:]=gr[:,sm-60:sm-8].mean((0,1));g_=cv2.GaussianBlur(g_,(0,0),16);g_=g_*.38+g_[:,60:sm].mean((0,1))*.62+np.array([10.,-6.,-6.]);deep=cv2.GaussianBlur(F[:,sm+30:],(0,0),20).mean((0,1))
k_=np.clip((xs-(seam-260))/620,0,1)[None,:,None];k_=k_*k_*(3-2*k_)*.5
fine=F-cv2.GaussianBlur(F,(0,0),1.6);fine[:,:sm]*=.25
G=np.clip(g_*(1-k_)+deep*k_+cv2.GaussianBlur(S,(0,0),.7)[...,None]*np.array([5.,13.,14.])+(.5-wv)[...,None]*15+fine*.4+cv2.GaussianBlur(noise((up,W),30),(0,0),3)[...,None]*4,0,255)
# 2. The water, from where the two halves meet: down along the join first, then loose strokes outward, top to bottom
t=twash-1.1;Wd=np.full((up,W),INF);top_=up-hgt(seam)
n=13
for i_,f in enumerate(np.linspace(.97,.03,n)):
    r_=rx(f*.86);sp=r_-seam;parts=[(seam+rng.uniform(1,9),r_+2)] if sp<150 else [(seam+rng.uniform(1,9),seam+sp*rng.uniform(.5,.64)),(seam+sp*rng.uniform(.38,.5),r_+4)]
    if i_%2:parts=[(b,a) for a,b in parts[::-1]]
    for a,b in parts:
        tilt=rng.uniform(-7,7);q=at(f,a,b,6);q=[(x_,y_+tilt*(m_/6-.5)) for m_,(x_,y_) in enumerate(q)];t=brush(Wd,smooth(q),rng.uniform(27,36),t,abs(b-a)/330+.2,wv)+rng.uniform(.03,.16)
Wd=fill(Wd,core&~side,.2);Wd[side]=INF;twater=t
# 3. The dots, from the lower left where the canvas turns pink, working up across the shape along a wandering diagonal
dk=((g_.mean(2)-cv2.GaussianBlur(F,(0,0),.8).mean(2))>30)&side
dist=ni.distance_transform_edt(dk);pk=(dist==ni.maximum_filter(dist,size=11))&(dist>2.1);mk,nd=ni.label(ni.binary_dilation(pk,iterations=1))
ii=ni.distance_transform_edt(mk==0,return_indices=True)[1];own=mk[tuple(ii)]
cen=np.array(ni.center_of_mass(np.ones_like(mk),mk,range(1,nd+1)));solid=(eT>200)&side
inner=cv2.erode(solid.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)),borderType=cv2.BORDER_REFLECT)>0
keep=np.array([inner[int(min(up-1,c[0])),int(min(W-1,c[1]))] for c in cen])
nx=noise((up,W),52)*34+noise((up,W),20)*9;ci=np.clip(cen.round().astype(int),0,[up-1,W-1]);dx_,dy_=cen[:,1]-l0,up-cen[:,0];u_=np.array([.80,.60])
pr=dx_*u_[0]+dy_*u_[1]+nx[ci[:,0],ci[:,1]];cr=-dx_*u_[1]+dy_*u_[0];bw=38;bd=np.floor(pr/bw).astype(int)
key=bd*1000.+np.where(bd%2==0,cr,-cr)+rng.normal(0,11,nd);od=[i for i in np.argsort(key) if keep[i]]
gapt=rng.lognormal(0,.5,len(od));n_=0
for i in range(len(od)):
    n_+=1
    if n_>rng.integers(9,26):gapt[i]+=rng.uniform(4,9);n_=0
gapt*=np.linspace(1.6,.8,len(od));ts=np.cumsum(gapt);td0=twater-.9;tdots=td0+20;ts=td0+ts/ts[-1]*(tdots-td0)
when=np.full(nd+1,INF);when[np.array(od)+1]=ts;dd=ni.distance_transform_edt(mk==0)
Dt=np.where(side,when[own]+.035*dd+.12*wv,INF);tF=np.where(side,Dt,Wd);endtop=twater
print('dots',len(od),'wash to',round(twash,1),'water to',round(twater,1),'dots to',round(tdots,1),'strokes',len(strokes))
# ---------------------------------------------------------------- the left
left=cv2.imread('left.png').astype(np.float32);LH,LW=left.shape[:2];y0=int(.83*h)
lr=smooth([(LW+a*w,b*h-y0) for a,b in J[2]['points']],10);lw=weave((LH,LW));L1=np.full((LH,LW),INF);L2=L1.copy()
mid=np.array([LW,(lr[0,1]+lr[-1,1])/2]);ring=lambda f:[tuple(mid+(p-mid)*f) for p in lr]
t=t0L=twater+1.5
sub=lambda p,a,b:p[int(a*len(p)):int(b*len(p))]
for f,a,b,wd in [(.28,0,1,40),(.62,0,.62,38),(.62,.45,1,38),(.86,1,.4,24),(.86,0,.66,24)]:
    q=ring(f);q=q[::-1] if a>b else q;a_,b_=(1-a,1-b) if a>b else (a,b);t=brush(L1,np.array(sub(q,a_,b_)),wd,t,.62+abs(b-a)*.35,lw)+rest()
eL=cut((LH,LW),np.vstack([lr,[[LW+4,lr[-1,1]],[LW+4,lr[0,1]]]]));L1=fill(L1,eL>0)
t-=.5
for f,a,b in [(.2,0,1),(.45,0,.6),(.45,.5,1),(.68,0,.5),(.68,.4,1),(.9,0,.55),(.9,.5,1)]:
    t=brush(L2,np.array(sub(ring(f),a,b)),24,t,.3+abs(b-a)*.28,lw)+rng.uniform(.04,.14)
L2=fill(L2,L1<INF,.2);L2[L1>=INF]=INF
GL=underpaint(left,70,40)
# the pool on the left waits until every dot is in, and half a second more
tdots=float(tF[side&(tF<INF)].max());Q=9.6/(tdots+.2)
for M in (tG,tF,L1,L2):M[M<INF]*=Q
first=float(min(L1.min(),L2.min()));wait_=tdots*Q+.5-first
for M in (L1,L2):M[M<INF]+=wait_
total=float(max(L1[L1<INF].max(),L2[L2<INF].max())+.2);print('total',round(total,1),'dots end',round(tdots*Q,2),'left from',round(first+wait_,2))
if __name__=='__main__':
    out={'top':pack('top',F,G,tG,tF,eT,[x0/w,-up/h,W/w,up/h],total),'left':pack('left',left,GL,L1,L2,eL,[-LW/w,y0/h,LW/w,LH/h],total)}
    json.dump(list(out.values()),open('fountain.json','w'))
    bg=np.array([248,255,255.]);fr=[]
    for tt in (.9,2.1,3.4,4.6,6.6,8.2,total+1):
        a=show(F,G,tG,tF,eT,tt,bg);b=show(left,GL,L1,L2,eL,tt,bg);c=np.full((up+300,LW+x0+W+60,3),255,np.float32);c[:]=bg
        c[up:,LW:]=P[:300,:c.shape[1]-LW];c[:up,LW+x0:LW+x0+W]=a;fr.append(c[:, LW+x0-60:]);lft=np.hstack([b,P[y0:y0+LH,:300]])
        if tt>total:L=lft
    cv2.imwrite('/tmp/p.png',np.vstack([f[:up+70] for f in fr]));cv2.imwrite('/tmp/p2.png',np.vstack([fr[-1][:600],cv2.copyMakeBorder(L[:260].astype(np.float32),0,0,0,fr[-1].shape[1]-L.shape[1],cv2.BORDER_CONSTANT)]))
