import cv2,numpy as np,json
a=cv2.imread('img-000.png');H,W=a.shape[:2]
reg=a[1950:2590,1750:4200].copy()      # the pool on the floor, full resolution
hsv=cv2.cvtColor(reg,cv2.COLOR_BGR2HSV);Hh,S,V=[c.astype(np.float32) for c in cv2.split(hsv)]
Vb=cv2.GaussianBlur(V,(0,0),.7);loc=cv2.GaussianBlur(V,(0,0),5)
lit=((Vb>loc-14)&(S>45)&(Vb>78)).astype(np.uint8)
lit=cv2.morphologyEx(lit,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
# split touching roses at their narrow necks
dist=cv2.distanceTransform(lit,cv2.DIST_L2,3)
core=cv2.GaussianBlur(Vb,(0,0),2.2)*(lit>0)
pk=(core>=cv2.dilate(core,np.ones((9,9)))-1e-3)&(dist>2.0)
n,mk=cv2.connectedComponents(pk.astype(np.uint8))
mk=mk+1;mk[lit==0]=0;mk[(lit>0)&(~pk)]=0
mk=cv2.watershed(cv2.merge([Vb.astype(np.uint8)]*3),mk.astype(np.int32))
out=[];rng=np.random.default_rng(3)
ids=np.unique(mk);ids=ids[ids>1];rng.shuffle(ids)
for i in ids:
    m=((mk==i)&(lit>0)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));m=(cv2.GaussianBlur(m.astype(np.float32),(0,0),1.2)>.5)
    ys,xs=np.nonzero(m)
    if len(ys)<60 or len(ys)>320:continue
    y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
    h,w=y1-y0,x1-x0
    if h<7 or w<7 or h>24 or w>24 or len(ys)/(h*w)<.6 or y0<2 or x0<2 or y1+2>reg.shape[0] or x1+2>reg.shape[1]:continue
    p=reg[y0-2:y1+2,x0-2:x1+2];mm=m[y0-2:y1+2,x0-2:x1+2].astype(np.float32)
    if p.shape[:2]!=mm.shape or p.shape[0]<5:continue
    al=cv2.GaussianBlur(mm,(0,0),.6)
    hue=float(np.median(Hh[ys,xs]));sat=float(np.median(S[ys,xs]));val=float(np.median(V[ys,xs]))
    kind='pink' if (hue>140 or hue<3) and sat<170 else 'orange' if 3<=hue<22 else 'purple' if 120<hue<=160 else 'other'
    if val<110:kind='deep'
    out.append((p,al,kind))
    if len(out)>=420:break
print(len(out),{k:sum(1 for o in out if o[2]==k) for k in ('pink','orange','purple','deep','other')})
SZ=28;C=24;rows=(len(out)+C-1)//C
A=np.zeros((rows*SZ,C*SZ,4),np.uint8);meta=[]
for k,(p,al,kind) in enumerate(out):
    h,w=al.shape;oy,ox=(SZ-h)//2,(SZ-w)//2;Y,X=(k//C)*SZ,(k%C)*SZ
    A[Y+oy:Y+oy+h,X+ox:X+ox+w,:3]=p;A[Y+oy:Y+oy+h,X+ox:X+ox+w,3]=np.clip(al*255,0,255)
    meta.append(kind)
cv2.imwrite('roses2.png',A);json.dump({'size':SZ,'cols':C,'kind':meta},open('roses2.json','w'))
v=np.full(A.shape[:2]+(3,),240,np.float32);al=A[...,3:]/255;v=v*(1-al)+A[...,:3]*al
cv2.imwrite('/tmp/a2.jpg',cv2.resize(v[:SZ*6,:SZ*24].astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
