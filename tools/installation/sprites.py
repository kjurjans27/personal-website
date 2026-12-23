import cv2,numpy as np,json
bg=cv2.imread('bg.png');H,W=bg.shape[:2]
hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV);S=hsv[...,1].astype(np.float32);V=hsv[...,2].astype(np.float32)
flo=((S>70)&(V>50)).astype(np.uint8)
flo[:960]=0;flo[:,:1150]=0          # the roses on the floor, away from the painting
cov=cv2.blur(flo.astype(np.float32),(41,41))
rng=np.random.default_rng(7)
ys,xs=np.nonzero(cov>.97);print('interior px',len(ys))
sprites=[]
def cut(cx,cy,R):
    p=bg[cy-R-4:cy+R+5,cx-R-4:cx+R+5].astype(np.float32);n=p.shape[0]
    yy,xx=np.mgrid[:n,:n]-n/2;ang=np.arctan2(yy,xx);r=np.hypot(xx,yy)
    edge=R*(1+.12*np.sin(2*ang+rng.uniform(0,6))+.1*np.sin(3*ang+rng.uniform(0,6))+.07*np.sin(5*ang+rng.uniform(0,6)))
    blob=np.clip((edge-r)/2.5,0,1)
    hs=cv2.cvtColor(p.astype(np.uint8),cv2.COLOR_BGR2HSV);bright=np.clip((hs[...,1].astype(np.float32)-60)/40,0,1)*np.clip((hs[...,2].astype(np.float32)-70)/40,0,1)
    ring=np.clip((r-(edge-7))/7,0,1)            # near the edge keep only whole, lit roses
    a=blob*(1-ring+ring*bright);a=cv2.GaussianBlur(a,(0,0),.6)
    core=(a>.9).astype(np.uint8);a=np.minimum(a,cv2.GaussianBlur(cv2.erode((a>.15).astype(np.float32),np.ones((3,3))),(0,0),.7))
    p=cv2.inpaint(np.clip(p,0,255).astype(np.uint8),(1-core)*255,3,cv2.INPAINT_TELEA).astype(np.float32)
    return p,a
SZ=56
atlas=[]
kinds=[]
hue=hsv[...,0].astype(int)
pinkish=np.nonzero((cov>.97)&(cv2.blur(((hue>150)|(hue<4)).astype(np.float32),(25,25))>.45))
orang=np.nonzero((cov>.97)&(cv2.blur(((hue>=4)&(hue<20)).astype(np.float32),(25,25))>.6))
print(len(pinkish[0]),len(orang[0]))
for k in range(48):
    src=pinkish if k%2 else orang
    i=rng.integers(len(src[0]));cy,cx=src[0][i],src[1][i]
    R=int(rng.choice([7,9,12,15,18,21]))
    p,a=cut(cx,cy,R)
    n=p.shape[0];tile=np.zeros((SZ,SZ,4),np.float32);o=(SZ-n)//2
    # its own small shadow on the wall
    sh=np.zeros((SZ,SZ),np.float32);sh[o+3:o+3+n,o+2:o+2+n]=a;sh=cv2.GaussianBlur(sh,(0,0),2.5)*.42
    col=np.zeros((SZ,SZ,3),np.float32);al=np.zeros((SZ,SZ),np.float32);col[o:o+n,o:o+n]=p;al[o:o+n,o:o+n]=a
    outa=al+sh*(1-al);outc=(col*al[...,None]+np.array([60,58,62])*(sh*(1-al))[...,None])/np.maximum(outa,1e-4)[...,None]
    tile[...,:3]=outc;tile[...,3]=outa*255;atlas.append(tile);kinds.append(R)
cols=8;rows=len(atlas)//cols
A=np.zeros((rows*SZ,cols*SZ,4),np.float32)
for k,t in enumerate(atlas):A[(k//cols)*SZ:(k//cols+1)*SZ,(k%cols)*SZ:(k%cols+1)*SZ]=t
cv2.imwrite('roses.png',np.clip(A,0,255).astype(np.uint8))
json.dump({'size':SZ,'cols':cols,'radius':kinds},open('roses.json','w'))
v=np.full((A.shape[0],A.shape[1],3),245,np.float32);v=v*(1-A[...,3:]/255)+A[...,:3]*(A[...,3:]/255)
cv2.imwrite('/tmp/atlas.jpg',cv2.resize(v,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
