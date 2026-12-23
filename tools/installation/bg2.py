import cv2,numpy as np
a=cv2.imread('img-000.png').astype(np.float32);H,W=a.shape[:2]    # her photo, 4241 x 2592
JY=2084                                                          # where wall meets floor
# 1. the pillar and the wall right of it, then the wall again from nearer the painting: the stretch between is taken out
P=a[:,0:620];R=a[:,1173:]
ov=60;t=np.linspace(0,1,ov)[None,:,None]
def lap_blend(A,B,m,levels=5):
    ga,gb,gm=[A],[B],[m]
    for _ in range(levels):ga.append(cv2.pyrDown(ga[-1]));gb.append(cv2.pyrDown(gb[-1]));gm.append(cv2.pyrDown(gm[-1]))
    out=ga[-1]*gm[-1][...,None]+gb[-1]*(1-gm[-1][...,None])
    for i in range(levels-1,-1,-1):
        sz=(ga[i].shape[1],ga[i].shape[0])
        la=ga[i]-cv2.pyrUp(ga[i+1],dstsize=sz);lb=gb[i]-cv2.pyrUp(gb[i+1],dstsize=sz)
        out=cv2.pyrUp(out,dstsize=sz)+la*gm[i][...,None]+lb*(1-gm[i][...,None])
    return out
# join over a 256-px window: pillar block wall (560..620 overlap) with wall from 1173
wjoin=256;A=a[:,620-wjoin//2:620+wjoin//2];B=a[:,1173+60-wjoin//2:1173+60+wjoin//2]
m=np.zeros(A.shape[:2],np.float32);m[:,:wjoin//2]=1;m=cv2.GaussianBlur(m,(0,0),6)
J=lap_blend(A,B,m)
right=np.concatenate([a[:,0:620-wjoin//2],J,a[:,1173+60+wjoin//2:]],1)    # pillar ... painting ... right pillar
# 2. wall to the left of the pillar: the wall beside it, mirrored, so its own wall-floor line carries on
LW=980
src=a[:,520:520+LW][:,::-1].copy()          # nearest the pillar on the right, mirrored
# its light: dimmer away from the painting's lights, as the wall falls away to the left
wall=np.arange(H)<JY-6;flo=np.arange(H)>JY+6
def profile(img,rows):return cv2.GaussianBlur(img[rows].mean(0)[None],(0,0),sigmaX=80,sigmaY=.1)[0]
pw=profile(src,wall);pf=profile(src,flo)
x=np.arange(LW)[:,None];near=pw[-60:].mean(0)*np.array([1.03,1.045,1.06]);far=near*.975
tw=far+(near-far)*(x/LW)**.8
nf=cv2.GaussianBlur(a,(0,0),3)[JY+20:,0:60].reshape(-1,3).mean(0);tf=nf*.97+(nf-nf*.97)*(x/LW)
gain=np.ones((H,LW,3),np.float32)
gw=tw/pw;gf=tf/pf;yy=np.arange(H)[:,None,None]
k=np.clip((yy-(JY-6))/12,0,1);gain=gw[None]*(1-k)+gf[None]*k
left=src*gain
d=cv2.GaussianBlur(left.mean(2),(0,0),1)
spots=((cv2.GaussianBlur(d,(0,0),6)-d)>18).astype(np.uint8);spots[:JY-80]=0;spots[JY+60:]=0
spots=cv2.dilate(spots,np.ones((9,9),np.uint8))
left=cv2.inpaint(np.clip(left,0,255).astype(np.uint8),spots*255,5,cv2.INPAINT_TELEA).astype(np.float32)
# the thin dark seam where wall meets floor, broken and uneven as on the right
rng=np.random.default_rng(4);ln=np.clip(rng.normal(.11,.05,LW),0,.25);ln=cv2.GaussianBlur(ln[None],(0,0),sigmaX=3,sigmaY=.1)[0]
ln*=(rng.random(LW)>.08)
for d_,w_ in ((-1,.5),(0,1),(1,.6),(2,.25)):left[JY+d_]*=(1-ln*w_)[:,None]
# the pillar casts a soft shadow on the wall just left of it and hides the wall's foot there
xx=np.arange(LW)[None,:]
sh=np.exp(-(LW-1-xx)/55.)*.08*(np.arange(H)[:,None]<JY+4)
left*=(1-sh[...,None])
# pillar's left edge: a thin line where its face turns away
img=np.concatenate([left,right],1)
E0=LW
img[:JY+12,E0:E0+2]*=.86;img[:JY+12,E0+2:E0+4]*=.95
# floor under the join between left wall and pillar
fm=np.zeros(img.shape[:2],np.float32);fm[JY+14:,E0-50:E0+50]=1;fm=cv2.GaussianBlur(fm,(0,0),18)
blur=cv2.GaussianBlur(img,(0,0),5);hp=img-blur
smooth=cv2.blur(img,(121,1))
img=img*(1-fm[...,None]*.7)+(smooth+hp)*(fm[...,None]*.7)
print(img.shape)
out=cv2.resize(np.clip(img,0,255),(2560,1440),interpolation=cv2.INTER_AREA)
cv2.imwrite('bg2.png',out.astype(np.uint8))
cv2.imwrite('/tmp/b.jpg',cv2.resize(out,(1280,720)).astype(np.uint8))
cv2.imwrite('/tmp/b2.jpg',out[900:1440,0:1100].astype(np.uint8))
print('scale', 2560/img.shape[1], 'pillar page x', E0*2560/img.shape[1], (E0+485)*2560/img.shape[1])
