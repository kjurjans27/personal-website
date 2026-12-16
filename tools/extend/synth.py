import numpy as np, cv2
P=cv2.imread('/home/claude/personal-website/uploads/fountain-of-collapsed-time.jpg');h,w=P.shape[:2]
def poly(shape,pts,W=w,H=h):
    m=np.zeros(shape,np.uint8);cv2.fillPoly(m,[np.round(np.array(pts)*[W,H]).astype(int)],1);return m
# places on the canvas to take paint from
DOT=[[(.245,.004),(.598,.004),(.598,.085),(.556,.085),(.55,.06),(.53,.042),(.47,.033),(.42,.036),(.37,.045),(.31,.05),(.27,.07),(.245,.1),(.232,.14),(.225,.155),(.19,.19),(.165,.21),(.125,.27),(.1,.3),(.075,.27),(.055,.21),(.07,.17),(.11,.12),(.15,.07),(.2,.025)],
     [(.838,.28),(.9,.29),(.955,.3),(.965,.32),(.94,.36),(.93,.42),(.93,.49),(.825,.49),(.82,.46),(.80,.43),(.82,.41),(.87,.40),(.90,.37),(.89,.35),(.85,.33)]]
WTOP=[[(.612,.004),(.785,.004),(.80,.02),(.825,.035),(.825,.09),(.612,.088)]]
WATER=WTOP+[[(.31,.63),(.335,.6),(.39,.588),(.45,.615),(.55,.592),(.55,.665),(.46,.67),(.39,.66),(.33,.645)],
       [(.79,.5),(.915,.502),(.885,.56),(.82,.69),(.73,.69),(.78,.6),(.86,.6),(.80,.55)],
       [(.33,.87),(.405,.872),(.5,.872),(.64,.845),(.655,.9),(.66,.965),(.6,.955),(.45,.935),(.36,.93),(.32,.90)]]
LEFT=[[(.004,.868),(.03,.855),(.07,.845),(.09,.845),(.094,.868),(.122,.87),(.124,.925),(.135,.925),(.15,.89),(.152,.94),(.1,.932),(.03,.93),(.004,.918)],WATER[3]]
def atlas(parts):
    """painting passages, also turned and mirrored, side by side"""
    tiles=[]
    for label,polys,turns in parts:
        for pl in polys:
            m=poly((h,w),pl);ys,xs=np.where(m);y0,y1,x0,x1=max(0,ys.min()-20),min(h,ys.max()+20),max(0,xs.min()-20),min(w,xs.max()+20)
            c=P[y0:y1,x0:x1];mm=m[y0:y1,x0:x1]
            for ang,flip in turns:
                C,M=(c[:,::-1],mm[:,::-1]) if flip else (c,mm)
                C=C.copy();M=M.copy()
                if ang:
                    H_,W_=M.shape;a=np.deg2rad(ang);nw=int(abs(W_*np.cos(a))+abs(H_*np.sin(a)))+4;nh=int(abs(H_*np.cos(a))+abs(W_*np.sin(a)))+4
                    T=cv2.getRotationMatrix2D((W_/2,H_/2),ang,1);T[0,2]+=nw/2-W_/2;T[1,2]+=nh/2-H_/2
                    C=cv2.warpAffine(C,T,(nw,nh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);M=cv2.warpAffine(M,T,(nw,nh),flags=cv2.INTER_NEAREST)
                tiles.append((C,M*(label+1)))
    tiles.sort(key=lambda t:-t[0].shape[0]);AW=2600;x=y=0;row=0;pos=[]
    for C,M in tiles:
        if x+C.shape[1]>AW:x=0;y+=row;row=0
        pos.append((x,y));x+=C.shape[1];row=max(row,C.shape[0])
    A=np.zeros((y+row,AW,3),np.uint8);L=np.zeros((y+row,AW),np.uint8)
    for (C,M),(x,y) in zip(tiles,pos):A[y:y+C.shape[0],x:x+C.shape[1]]=C;L[y:y+C.shape[0],x:x+C.shape[1]]=M
    return A,L
