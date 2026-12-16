import numpy as np, cv2, sys, maxflow
from synth import P,h,w,poly,atlas,DOT,WTOP,WATER,LEFT
def quilt(T,known,want,A,AM,size,step,seed,edgew=3.,tone=None,order=None,tol=.12,tw_=.75):
    """Fill `want` with whole passages from the atlas A (allowed where AM), each joined to its neighbours along the least visible path."""
    rng=np.random.default_rng(seed);T=T.astype(np.float32).copy();fill=known.copy().astype(np.uint8);H,W=fill.shape;Af=A.astype(np.float32)
    used=np.zeros(AM.shape,np.float32);sw,sh=size
    ok0=cv2.erode(AM.astype(np.uint8),np.ones((sh,sw),np.uint8),anchor=(0,0),borderValue=0)  # top-left corners where the whole passage is paint
    Abl=cv2.GaussianBlur(Af,(0,0),1.2)
    cells=[(x,y) for y in range(H-sh,-sh,-step[1]) for x in range(-sw//3,W,step[0])] if order is None else order
    for (x,y) in cells:
        x=int(x+rng.integers(-8,9));y=int(y)
        X0,Y0,X1,Y1=max(0,x),max(0,y),min(W,x+sw),min(H,y+sh)
        if X1-X0<12 or Y1-Y0<12 or not (want[Y0:Y1,X0:X1]&(fill[Y0:Y1,X0:X1]==0)).any():continue
        tm=np.zeros((sh,sw,3),np.float32);m=np.zeros((sh,sw),np.float32)
        tm[Y0-y:Y1-y,X0-x:X1-x]=T[Y0:Y1,X0:X1];f=fill[Y0:Y1,X0:X1];kn=known[Y0:Y1,X0:X1];m[Y0-y:Y1-y,X0-x:X1-x]=np.where(kn>0,edgew,f)
        if m.sum()>0:
            tb=cv2.GaussianBlur(tm*(m>0)[...,None],(0,0),1.2)/np.maximum(cv2.GaussianBlur((m>0).astype(np.float32),(0,0),1.2),.2)[...,None]
            e=cv2.matchTemplate(Abl,tb,cv2.TM_SQDIFF,mask=np.repeat(m[...,None],3,2))/m.sum()/3
        else:e=np.zeros((A.shape[0]-sh+1,A.shape[1]-sw+1),np.float32)
        ok=ok0[:e.shape[0],:e.shape[1]]>0;us=cv2.boxFilter(used,-1,(sw,sh),anchor=(0,0),borderType=cv2.BORDER_CONSTANT)[:e.shape[0],:e.shape[1]]
        e=np.where(ok,e*(1+1.6*us)+120*us+np.where(AM[:e.shape[0],:e.shape[1]]>1,250,0),1e12);lo=e.min();assert lo<1e11,'passage too large for its source';c=np.argwhere(e<=lo*(1+tol)+1);v,u=c[rng.integers(len(c))];used[v:v+sh,u:u+sw]+=1
        p=Af[v:v+sh,u:u+sw];
        if tone is not None:
            want_=tone[Y0:Y1,X0:X1].reshape(-1,3).mean(0);p=p+(want_-p.reshape(-1,3).mean(0))*tw_
        p=p[Y0-y:Y1-y,X0-x:X1-x];cur=T[Y0:Y1,X0:X1];H2,W2=f.shape
        # cut
        d=np.linalg.norm(cv2.GaussianBlur(cur,(0,0),.8)-cv2.GaussianBlur(p,(0,0),.8),axis=2)+2;d=np.where(f>0,d,d)
        g=maxflow.Graph[float]();n=g.add_grid_nodes((H2,W2));wx=np.zeros_like(d);wx[:,:-1]=d[:,:-1]+d[:,1:];wy=np.zeros_like(d);wy[:-1]=d[:-1]+d[1:]
        g.add_grid_edges(n,wx,structure=np.array([[0,0,0],[0,0,1],[0,0,0]]),symmetric=True);g.add_grid_edges(n,wy,structure=np.array([[0,0,0],[0,0,0],[0,1,0]]),symmetric=True)
        old=np.zeros((H2,W2));new=np.zeros((H2,W2));old[kn>0]=1e9;new[f==0]=1e9
        # passage borders that touch existing paint must stay old
        b=np.zeros((H2,W2),bool)
        if Y0==y:b[0]=1
        if Y1==y+sh:b[-1]=1
        if X0==x:b[:,0]=1
        if X1==x+sw:b[:,-1]=1
        old[b&(f>0)]=1e9;g.add_grid_tedges(n,new,old);g.maxflow();take=g.get_grid_segments(n)==0
        take=(take|(f==0))&(kn==0)
        # a pixel or two of softness, as wet paint has
        a=cv2.GaussianBlur(take.astype(np.float32),(0,0),.9);a[f==0]=1;a[kn>0]=0
        T[Y0:Y1,X0:X1]=cur*(1-a[...,None])+p*a[...,None];fill[Y0:Y1,X0:X1]=1
    return np.clip(T,0,255).astype(np.uint8)
if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 3
    up,dn=215,34;x0,xs,x1=int(.2*w),int(.602*w),int(.83*w)
    def edge_tone(strip,H_):
        t=cv2.GaussianBlur(strip.astype(np.float32),(0,0),28).mean(0,keepdims=True);return np.repeat(t,H_,0)
    A,M=atlas([(0,DOT[:1],[(0,0),(0,1),(180,0),(180,1)]),(1,DOT[1:],[(0,0),(180,0)])])
    T=np.zeros((up+dn,xs-x0,3),np.uint8);T[up:]=P[:dn,x0:xs];k=np.zeros(T.shape[:2],np.uint8);k[up:]=1;k[up:,:int((.25-.2)*w)]=0
    e=P[4:70,x0:xs].copy();e[:,:int(.05*w)]=P[4:70,int(.26*w):int(.31*w)][:,:int(.05*w)]
    dots=quilt(T,k,np.ones_like(k),A,M,(118,84),(78,50),seed,tone=edge_tone(e,up+dn))
    SWIRL=[(.31,.63),(.335,.6),(.39,.588),(.45,.615),(.55,.592),(.55,.665),(.46,.67),(.39,.66),(.33,.645)]
    A2,M2=atlas([(0,WTOP,[(0,0),(0,1),(14,0),(-14,0),(14,1),(-14,1)]),(0,[SWIRL,WATER[2]],[(0,0),(0,1),(20,0),(-20,0)])])
    T=np.zeros((up+dn,x1-xs,3),np.uint8);T[up:]=P[:dn,xs:x1];k=np.zeros(T.shape[:2],np.uint8);k[up:]=1;k[up:,int((.785-.602)*w):]=0
    e=P[4:100,xs:x1].copy();e[:,int(.18*w):]=P[4:100,int(.75*w):int(.78*w)].mean((0,1))
    water=quilt(T,k,np.ones_like(k),A2,M2,(190,105),(120,62),seed+1,tone=edge_tone(e,up+dn),tw_=.6)
    top=np.hstack([dots,water])[:up];cv2.imwrite('top.png',top)
    cv2.imwrite('/tmp/s1.png',np.vstack([top,P[:200,x0:x1]]))
    lf,rt=130,34;y0,y1=int(.83*h),int(.95*h)
    T=np.zeros((y1-y0,lf+rt,3),np.uint8);T[:,lf:]=P[y0:y1,:rt];k=np.zeros(T.shape[:2],np.uint8);m=poly((h,w),[(0,.8655),(.02,.858),(.06,.846),(.06,.934),(.03,.931),(.0,.919)])[y0:y1,:rt];k[:,lf:]=m
    POOL=[WATER[3],SWIRL,WTOP[0],[(.004,.868),(.03,.855),(.045,.85),(.045,.865),(.02,.885),(.02,.905),(.05,.918),(.15,.922),(.152,.94),(.1,.932),(.03,.93),(.004,.918)]]
    A3,M3=atlas([(0,POOL,[(0,0),(0,1),(180,0),(180,1),(90,0),(-90,0),(90,1),(-90,1),(45,0),(-45,0),(135,0),(-135,0)])])
    tn=np.ones(T.shape,np.float32)*P[int(.875*h):int(.915*h),5:60].reshape(-1,3).mean(0)
    left=quilt(T,k,np.ones_like(k),A3,M3,(120,120),(60,60),seed+2,order=[(44,70),(44,0),(44,140),(-30,40),(-30,130),(-30,-20),(44,200),(-30,200)],tone=tn,tw_=.7);cv2.imwrite('left.png',left[:,:lf])
    cv2.imwrite('/tmp/s2.png',cv2.resize(np.hstack([left[:,:lf],P[y0:y1,:400]]),None,fx=2,fy=2))
