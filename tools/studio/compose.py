import cv2, numpy as np, cairocffi as cairo, math, json, sys
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 4)
W,H=2400,1350;FL=1148            # floor line on the wall
CX0,CX1=830,1170                 # the divider
def noise(h,w,s,amp=1):
    n=cv2.resize(rng.standard_normal((max(2,int(h/s)),max(2,int(w/s)))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC);return n/(n.std()+1e-6)*amp
def grain_from(img,box,h,w,tile=200):
    """the photo's own fine grain, cut into patches and laid down again in random order"""
    x0,y0,x1,y1=box;src=img[y0:y1,x0:x1].astype(np.float32);hp=np.clip(src-cv2.GaussianBlur(src,(0,0),12),-10,10)
    out=np.zeros((h,w,3),np.float32);wt=np.zeros((h,w,1),np.float32);win=np.outer(np.hanning(tile),np.hanning(tile)).astype(np.float32)[...,None]+1e-3
    for y in range(-tile//2,h,tile//2):
        for x in range(-tile//2,w,tile//2):
            sy=rng.integers(0,hp.shape[0]-tile);sx=rng.integers(0,hp.shape[1]-tile);p=hp[sy:sy+tile,sx:sx+tile]
            if rng.random()<.5:p=p[:,::-1]
            Y0,X0=max(0,y),max(0,x);Y1,X1=min(h,y+tile),min(w,x+tile);out[Y0:Y1,X0:X1]+=(p*win)[Y0-y:Y1-y,X0-x:X1-x];wt[Y0:Y1,X0:X1]+=win[Y0-y:Y1-y,X0-x:X1-x]
    return out/wt
wall_ph=cv2.imread('wall.jpg');board=cv2.imread('board.jpg')
# ---- wall: soft daylight from the upper left, a little cooler and greyer towards the floor
yy,xx=np.mgrid[:H,:W].astype(np.float32)
light=1-.10*((xx/W-.15)**2+(yy/H-.05)**2)**.5-.05*(yy/FL)**2+noise(H,W,300,.006)+noise(H,W,90,.003)
base=np.array([236,238,236],np.float32)   # BGR
wall=base*light[...,None]+grain_from(wall_ph,(1350,180,2300,440),H,W)*.55
# scuffs and old marks low on the wall, as in a working studio
S=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H);c=cairo.Context(S)
def splash(x,y,r,col,a,squash=1.):
    c.set_source_rgba(*col,a);n=rng.integers(5,11)
    c.save();c.translate(x,y);c.scale(1,squash);c.move_to(r,0)
    for k in range(1,n*3+1):
        t=k/(n*3)*2*math.pi;q=r*(.75+.5*rng.random());c.line_to(q*math.cos(t),q*math.sin(t))
    c.close_path();c.fill();c.restore()
    for _ in range(rng.integers(2,9)):
        a2=rng.uniform(0,2*math.pi);d=r*rng.uniform(1.2,3.5);c.arc(x+d*math.cos(a2),y+d*math.sin(a2)*squash,r*rng.uniform(.06,.22),0,2*math.pi);c.fill()
cols=[(.35,.55,.85),(.85,.35,.3),(.9,.75,.3),(.55,.45,.35),(.4,.7,.6)]
for _ in range(45):
    x=rng.uniform(0,W);y=FL-abs(rng.normal(0,70));splash(x,y,rng.uniform(.8,3.5),cols[rng.integers(len(cols))],rng.uniform(.25,.6))
for _ in range(5):   # brushed smears where things leant
    x=rng.uniform(0,W);y=FL-rng.uniform(20,160);c.set_source_rgba(*cols[rng.integers(len(cols))],rng.uniform(.12,.3));c.set_line_width(rng.uniform(3,9));c.move_to(x,y);c.curve_to(x+rng.uniform(-20,20),y+20,x+rng.uniform(-40,40),y+40,x+rng.uniform(-60,60),y+rng.uniform(30,70));c.stroke()
a=np.ndarray((H,W,4),np.uint8,S.get_data()).astype(np.float32)/255
img=wall*(1-a[...,3:])+a[...,[0,1,2]]*255*(a[...,3:]>0)*1+0
img=wall*(1-a[...,3:])+(a[...,:3]*255)   # premultiplied
# ---- floor: worn concrete under years of paint, in yellows, reds and light browns
FH=900;fw=3200;fh=FH
f=np.full((fh,fw,3),[150,182,208],np.float32)   # warm grey-beige
f+=noise(fh,fw,400,8)[...,None]+noise(fh,fw,60,5)[...,None]+noise(fh,fw,8,6)[...,None]+noise(fh,fw,2,5)[...,None]
stain=[(60,175,215),(70,120,200),(115,150,190),(90,190,230),(150,170,185),(80,90,170)]   # BGR: ochre, red-brown, light brown, yellow, putty, red
for col in stain:
    m=np.clip(noise(fh,fw,rng.uniform(90,260),1)-rng.uniform(.6,1.3),0,1)**1.3;m*=np.clip(noise(fh,fw,25,1)*.35+.75,0,1);a_=rng.uniform(.35,.7)
    f=f*(1-m[...,None]*a_)+np.array(col,np.float32)*m[...,None]*a_
S=cairo.ImageSurface(cairo.FORMAT_ARGB32,fw,fh);c=cairo.Context(S)
fc=[(.95,.95,.92),(.95,.8,.25),(.85,.3,.2),(.6,.4,.25),(.3,.45,.8),(.15,.15,.15),(.9,.6,.2),(.75,.25,.35)]
wts=np.array([5,4,3,3,1.2,1.5,2,1]);wts/=wts.sum()
for _ in range(650):
    k=rng.choice(len(fc),p=wts);splash(rng.uniform(0,fw),rng.uniform(0,fh),abs(rng.lognormal(1.2,.8)),fc[k],rng.uniform(.5,.95))
for _ in range(70):   # soft smears where paint was wiped or walked through
    k=rng.choice(len(fc),p=wts);x,y=rng.uniform(0,fw),rng.uniform(0,fh);L=rng.uniform(40,260);th=rng.uniform(-.4,.4)
    for j in range(int(L/3)):
        c.set_source_rgba(*fc[k],rng.uniform(.015,.05));c.arc(x+j*3*math.cos(th),y+j*3*math.sin(th)+rng.normal(0,2),rng.uniform(6,22),0,2*math.pi);c.fill()
for _ in range(2600):   # the fine white and pale flecks that cover an old studio floor
    k=rng.choice([0,0,0,1,6,3]);c.set_source_rgba(*fc[k],rng.uniform(.4,.9));c.arc(rng.uniform(0,fw),rng.uniform(0,fh),abs(rng.lognormal(-.2,.6)),0,2*math.pi);c.fill()
a=cv2.GaussianBlur(np.ndarray((fh,fw,4),np.uint8,S.get_data()).astype(np.float32)/255,(0,0),.7)
wear=np.clip(.72+.3*noise(fh,fw,3,1)+.15*noise(fh,fw,14,1),0,1)[...,None]   # paint worn into the concrete, not sitting on top
a=a*wear;f=f*(1-a[...,3:])+a[...,:3]*255
rim=cv2.GaussianBlur(a[...,3],(0,0),2)-a[...,3];f*=(1-np.clip(rim,0,1)*.25)[...,None]
f+=noise(fh,fw,1.2,3)[...,None]
# lay the floor into the room: the far edge meets the wall, the near edge runs off the bottom
src=np.float32([[0,0],[fw,0],[fw,fh],[0,fh]]);dst=np.float32([[-150,FL],[W+150,FL],[W+1400,H+700],[-1400,H+700]])
M=cv2.getPerspectiveTransform(src,dst);fl=cv2.warpPerspective(np.clip(f,0,255).astype(np.uint8),M,(W,H),flags=cv2.INTER_AREA).astype(np.float32)
fm=(yy>=FL).astype(np.float32);fm=cv2.GaussianBlur(fm,(0,0),.8)[...,None]
fl*=(1-.18*np.exp(-(yy-FL)/18)*(yy>=FL))[...,None]   # shadow where the floor meets the wall
fl*=(1-.12*((yy-FL)/(H-FL)).clip(0,1)**1.5)[...,None]
img=img*(1-fm)+fl*fm
img[FL-2:FL+1]*=.93
cv2.imwrite('base.png',np.clip(img,0,255).astype(np.uint8))
