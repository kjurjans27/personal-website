import cv2, numpy as np, cairocffi as cairo, math, json
rng=np.random.default_rng(11)
img=cv2.imread('base.png').astype(np.float32);H,W=img.shape[:2];FL=1148
board=cv2.imread('board.jpg')
CX0,CX1=870,1060; SIDE=22          # column face and its shaded right side
def over(dst,src,alpha,x,y):
    h,w=src.shape[:2];X0,Y0=max(0,x),max(0,y);X1,Y1=min(W,x+w),min(H,y+h)
    if X1<=X0 or Y1<=Y0:return
    s=src[Y0-y:Y1-y,X0-x:X1-x].astype(np.float32);a=alpha[Y0-y:Y1-y,X0-x:X1-x,None].astype(np.float32)
    dst[Y0:Y1,X0:X1]=dst[Y0:Y1,X0:X1]*(1-a)+s*a
def shadow(dst,mask,x,y,blur,strength,dx=0,dy=0):
    p=int(blur*3)+2;m=np.pad(mask.astype(np.float32),p);m=cv2.GaussianBlur(m,(0,0),blur);over(dst,np.zeros(m.shape+(3,),np.float32),m*strength,x+dx-p,y+dy-p)
# ---- the column: same white as the wall, softly lit from the left
col=img[:FL,CX0:CX1+SIDE].copy()
yy,xx=np.mgrid[:FL,:CX1+SIDE-CX0].astype(np.float32)
col*=(1.02-.03*xx/(CX1-CX0))[...,None]
col[:,CX1-CX0:]*=np.linspace(.86,.80,SIDE)[None,:,None]
shadow(img,np.ones((FL+80,40)),CX1+SIDE-30,-40,18,.10)                    # it stands slightly forward of the wall
img[:FL,CX0:CX1+SIDE]=col
img[:FL,CX0:CX0+2]*=.9;img[:FL,CX1-1:CX1+1]*=.94
# ---- plywood board with taped sketches, screwed to the column
src=board[:,90:640].astype(np.float32)
paper=np.array([177,193,215],np.float32);gain=1+.65*(np.array([232,234,234])/paper-1)
src=np.clip(src*gain*1.02,0,255)
bw=CX1-CX0-14;sc=bw/src.shape[1];bh=int(src.shape[0]*sc)
bd=cv2.resize(src,(bw,bh),interpolation=cv2.INTER_AREA);by=-12
shadow(img,np.ones((bh,bw)),CX0+7,by,5,.30,3,5)
img[by+bh-1+0:by+bh+3,CX0+7:CX0+7+bw]*=.55
over(img,bd,np.ones(bd.shape[:2]),CX0+7,by)
BOT=by+bh
# ---- tape: texture from her grey duct tape, torn ends, in the colours she uses
tex=board[985:1120,1420:1595].astype(np.float32);tl=cv2.cvtColor(tex.astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32);tl=tl/tl.mean()
TAPE={'grey':(104,104,102),'green':(128,146,112),'blue':(140,60,30),'masking':(172,206,222),'blue2':(186,156,120)}
def tape(x,y,w,h,ang,kind,a=.97):
    S=int(math.hypot(w,h))+8;pat=cv2.resize(tl,(w,h));col=np.array(TAPE[kind],np.float32)
    if kind=='masking':pat=1+(pat-1)*.35
    t=np.clip(pat[...,None]*col,0,255)
    m=np.ones((h,w),np.float32)
    for side in (0,w-1):                            # torn ends
        e=np.cumsum(rng.normal(0,1.1,h));e=(e-e.min())/(np.ptp(e)+1e-6)*rng.uniform(2,7)
        for r in range(h):
            k=int(e[r]);
            if side==0:m[r,:k]=0
            else:m[r,w-1-k:]=0
    m=cv2.GaussianBlur(m,(0,0),.6)*a
    t=np.dstack([t,m*255]);Mx=cv2.getRotationMatrix2D((w/2,h/2),ang,1);Mx[:,2]+=[(S-w)/2,(S-h)/2]
    t=cv2.warpAffine(t,Mx,(S,S),flags=cv2.INTER_LINEAR)
    al=t[...,3]/255;shadow(img,al,x-S//2,y-S//2,1.5,.18,1,2);over(img,t[...,:3],al,x-S//2,y-S//2)
# tape left behind on the walls where works hung and came down
spots=[]
for _ in range(11):
    x=rng.uniform(40,W-40)
    if CX0-30<x<CX1+50:continue
    y=rng.uniform(60,FL-140)
    if x<CX0 and y<480:continue   # leave the corner with her name and text clear
    k=rng.choice(['grey','masking','masking','grey','green','blue2'],p=[.3,.25,.2,.1,.08,.07])
    tape(int(x),int(y),int(rng.uniform(34,70)),int(rng.uniform(16,24)),rng.uniform(-30,30),k,rng.uniform(.8,.97))
    if rng.random()<.25:tape(int(x+rng.uniform(-60,60)),int(y+rng.uniform(-10,10)),int(rng.uniform(15,40)),int(rng.uniform(14,22)),rng.uniform(-50,50),k,.9)
# a line of blue painter's tape along the wall, like a measured hang line, partly peeled
S=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H);c=cairo.Context(S)
def strip(x0,y0,x1,y1,w,col,a):
    c.set_source_rgba(*col,a);c.set_line_width(w);c.move_to(x0,y0);c.line_to(x1,y1);c.stroke()
strip(70,478,420,475,6,(.5,.66,.82),.5)
for _ in range(40):   # nail holes and small dents
    x=rng.uniform(0,W);y=rng.uniform(80,FL-150);c.set_source_rgba(.25,.24,.22,rng.uniform(.25,.5));c.arc(x,y,rng.uniform(1,2.2),0,7);c.fill()
# paint marks near the column and the base of the walls
for _ in range(5):
    x=rng.uniform(0,W);y=rng.uniform(FL-260,FL-15);cc=[(.85,.35,.3),(.9,.72,.25),(.35,.5,.85),(.55,.4,.3)][rng.integers(4)]
    c.set_source_rgba(*cc,rng.uniform(.2,.45));c.set_line_width(rng.uniform(1.5,4));c.move_to(x,y)
    c.curve_to(x+rng.uniform(-8,8),y+rng.uniform(10,40),x+rng.uniform(-8,8),y+rng.uniform(30,80),x+rng.uniform(-4,4),y+rng.uniform(20,50));c.stroke()
# scuffs low on the column
for _ in range(30):
    x=rng.uniform(CX0+4,CX1);y=rng.uniform(BOT+10,FL-5);c.set_source_rgba(.35,.3,.25,rng.uniform(.05,.18));c.set_line_width(rng.uniform(1,3))
    c.move_to(x,y);c.line_to(x+rng.uniform(-25,25),y+rng.uniform(-6,6));c.stroke()
a=np.ndarray((H,W,4),np.uint8,S.get_data()).astype(np.float32)/255;img=img*(1-a[...,3:])+a[...,:3]*255
# ---- floor: the column's base and its shadow
shadow(img,np.ones((26,CX1+SIDE-CX0+40)),CX0-20,FL-6,9,.35)

# ---- things on the floor
def place(png,x,y,h,shadow_w=1.):
    p=cv2.imread(png,cv2.IMREAD_UNCHANGED);sc=h/p.shape[0];p=cv2.resize(p,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
    al=p[...,3].astype(np.float32)/255;ph,pw=al.shape
    e=np.zeros((ph//3+20,int(pw*1.3)));cv2.ellipse(e,(e.shape[1]//2,e.shape[0]//2),(int(pw*.55*shadow_w),max(4,ph//10)),0,0,360,1,-1)
    shadow(img,e,x-e.shape[1]//2,y-e.shape[0]//2,6,.45)
    over(img,p[...,:3].astype(np.float32)*1.05,al,x-pw//2,y-ph+4)
json.dump({'col':[CX0,CX1+SIDE],'floor':FL,'board_bottom':BOT},open('layout.json','w'))
np.save('/tmp/s2.npy',img.astype(np.float32))
cv2.imwrite('stage2.png',np.clip(img,0,255).astype(np.uint8))
# ---- the blue paint bowl from her table, cut out by hand
t=cv2.imread('table.jpg');crop=t[1700:1890,1150:1330].copy()
m=np.zeros(crop.shape[:2],np.uint8);cv2.ellipse(m,(90,70),(70,43),0,0,360,255,-1)
cv2.fillPoly(m,[np.array([[22,78],[160,78],[140,160],[118,170],[80,170],[58,162]])],255);cv2.ellipse(m,(98,160),(40,10),0,0,180,255,-1)
cv2.imwrite('props/bowl.png',np.dstack([crop,cv2.GaussianBlur(m,(0,0),1)]))
place('props/bowl.png',1150,1318,92)
# ---- brushes and a jar of water drawn in her table's colours
SH=cairo.ImageSurface(cairo.FORMAT_A8,W,H);cs=cairo.Context(SH)
S=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H);c=cairo.Context(S)
def brush(x,y,L,ang,handle,tip,wd):
    cs.save();cs.translate(x+3,y+wd*.8);cs.rotate(ang);cs.set_line_width(wd*.9);cs.set_source_rgba(0,0,0,1);cs.move_to(L*.05,0);cs.line_to(L*.95,0);cs.stroke();cs.restore()
    c.save();c.translate(x,y);c.rotate(ang)
    g=cairo.LinearGradient(0,-wd/2,0,wd/2);g.add_color_stop_rgb(0,*[min(1,v*1.25) for v in handle]);g.add_color_stop_rgb(.5,*handle);g.add_color_stop_rgb(1,*[v*.6 for v in handle])
    c.set_source(g);c.move_to(L*.32,-wd*.55);c.line_to(L*.95,-wd*.32);c.arc(L*.95,0,wd*.32,-math.pi/2,math.pi/2);c.line_to(L*.32,wd*.55);c.close_path();c.fill()
    g=cairo.LinearGradient(0,-wd/2,0,wd/2);g.add_color_stop_rgb(0,.92,.92,.9);g.add_color_stop_rgb(.5,.62,.62,.62);g.add_color_stop_rgb(1,.35,.35,.36)
    c.set_source(g);c.rectangle(L*.17,-wd*.6,L*.16,wd*1.2);c.fill()
    c.set_source_rgb(*tip);c.move_to(L*.17,-wd*.6);c.curve_to(L*.08,-wd*.7,L*.03,-wd*.2,0,0);c.curve_to(L*.03,wd*.2,L*.08,wd*.7,L*.17,wd*.6);c.close_path();c.fill()
    c.set_source_rgba(*tip,.5);c.rectangle(L*.17,-wd*.6,L*.05,wd*1.2);c.fill()
    c.restore()
brush(1040,1325,150,-.22,(.12,.12,.13),(.25,.45,.85),7)
brush(1420,1300,180,3.0,(.78,.6,.38),(.9,.75,.3),8)
brush(700,1215,130,.4,(.55,.15,.12),(.85,.3,.25),6)
brush(1560,1250,110,-2.7,(.12,.12,.13),(.95,.93,.88),5)
brush(260,1320,170,.08,(.78,.6,.38),(.35,.55,.85),8)
SH.flush();sh=np.ndarray((H,SH.get_stride()),np.uint8,SH.get_data())[:, :W].astype(np.float32)/255;sh=cv2.GaussianBlur(sh,(0,0),3)*.35;img*=(1-sh[...,None])
a=np.ndarray((H,W,4),np.uint8,S.get_data()).astype(np.float32)/255;img=img*(1-a[...,3:])+a[...,:3]*255
def jar(x,y,w,h,body,paint):
    S=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H);c=cairo.Context(S)
    c.set_source_rgba(0,0,0,.28);c.save();c.translate(x+8,y);c.scale(w*.75,h*.12);c.arc(0,0,1,0,7);c.restore();c.fill()
    g=cairo.LinearGradient(x-w/2,0,x+w/2,0)
    for k,v in ((0,.75),(.3,1.08),(.55,.95),(1,.6)):g.add_color_stop_rgb(k,*[min(1,q*v) for q in body])
    c.set_source(g);c.move_to(x-w/2,y-h);c.line_to(x-w/2,y);c.save();c.translate(x,y);c.scale(w/2,w*.18);c.arc(0,0,1,math.pi,0);c.restore()
    c.line_to(x+w/2,y-h);c.close_path();c.fill()
    c.set_source_rgb(*[v*.85 for v in body]);c.save();c.translate(x,y-h);c.scale(w/2,w*.18);c.arc(0,0,1,0,7);c.restore();c.fill()
    c.set_source_rgb(*paint);c.save();c.translate(x,y-h);c.scale(w/2*.86,w*.15);c.arc(0,0,1,0,7);c.restore();c.fill()
    for _ in range(4):   # drips down the side
        dx=rng.uniform(-w*.4,w*.4);c.set_source_rgb(*paint);c.set_line_width(rng.uniform(2,4));c.move_to(x+dx,y-h+w*.1);c.line_to(x+dx+rng.uniform(-2,2),y-h+rng.uniform(10,h*.6));c.stroke()
    a=np.ndarray((H,W,4),np.uint8,S.get_data()).astype(np.float32)/255;return a
cv2.imwrite('stage2.png',np.clip(img,0,255).astype(np.uint8))
