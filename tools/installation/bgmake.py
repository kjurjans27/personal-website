import cv2,numpy as np
c=cv2.imread('comp.png').astype(np.float32);H,W=c.shape[:2]
c[:7,:572]=c[7:8,:572];c[:3,572:839]=c[3:4,572:839];c[:1,839:]=c[1:2,839:]
c[:,572:839]*=np.array([.955,1.0,1.053],np.float32)
c[:,:572]*=np.array([.988,1.0,1.016],np.float32)
X0,X1=572,839;FY=1178
strip=c[:,X0:X1].copy();hp=strip-cv2.GaussianBlur(strip,(0,0),6)
L=cv2.GaussianBlur(c[:,X0-40:X0-2],(0,0),3).mean(1);R=cv2.GaussianBlur(c[:,X1+2:X1+40],(0,0),3).mean(1)
t=np.linspace(0,1,X1-X0)[None,:,None];newf=L[:,None,:]*(1-t)+R[:,None,:]*t+hp*.8
yy=np.arange(H)[:,None,None];fm=np.clip((yy-FY)/5,0,1);strip=strip*(1-fm)+newf*fm
strip*=1-np.exp(-np.clip(yy-FY,0,None)/12)*(yy>=FY)*.08
c[:,X0:X1]=strip
for xe in (X0,X1):
    for k in range(-24,25):
        x=xe+k;w=.5*(1-abs(k)/25)
        c[FY+3:,x]=c[FY+3:,x]*(1-w)+cv2.GaussianBlur(c[FY+3:,x-4:x+5],(0,0),3)[:,4]*w
cv2.imwrite('bg.png',np.clip(c,0,255).astype(np.uint8))
