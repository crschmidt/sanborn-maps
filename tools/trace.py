"""Sanborn section -> building parts. Colour gives the mask, structural ink gives the walls,
broken partition lines are joined when two loose ends point at each other."""
import cv2, numpy as np, collections
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.segmentation import watershed
def near(zero):
    '''index of the nearest pixel where zero is True'''
    d,l=cv2.distanceTransformWithLabels((~zero).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    t=np.zeros(l.max()+1,np.int64); yy=np.flatnonzero(zero); t[l.ravel()[yy]]=yy; return t[l]
def big3(m,op,n):
    '''large opening or closing done on a third-size copy'''
    h,w=m.shape; z=cv2.resize(m,(w//3+1,h//3+1),interpolation=cv2.INTER_NEAREST)
    return cv2.resize(cv2.morphologyEx(z,op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))),(w,h),interpolation=cv2.INTER_NEAREST)
def lmax(v,l,n):
    o=np.zeros(n,v.dtype); i=l>0; np.maximum.at(o,l[i],v[i]); return o
edt=lambda m:cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
def trace(RGB,cuts=(),own=None):
    '''labels, colour class, ink and wall pixels for the buildings of one window'''
    H,W=RGB.shape[:2]
    lum=cv2.transform(RGB,np.full((1,3),1/3,np.float32)); sm=cv2.GaussianBlur(RGB,(0,0),1.5).astype(np.int16)
    r,g,b=sm[...,0],sm[...,1],sm[...,2]
    mx=np.maximum(np.maximum(r,g),b); mn=np.minimum(np.minimum(r,g),b)
    ink=lum<125
    col=np.zeros((H,W),np.uint8); ok=((mx-mn)*5>mx)&(mx>100)&~ink
    col[ok&(b<g)&(r>g-5)&(g-b>45)]=1              # yellow, wood
    col[ok&(b<g-22)&(r>g-5)]=1                   # stained yellow
    col[ok&(b<g-22)&(r-g>22)&((r-g)*20>(r-b)*7)]=5   # tan, fireproof: redder than any stain
    col[ok&(r-g>45)&(b>g-25)]=2                           # pink, brick
    cool=(g-r>14)&(mx>100)&~ink                  # green and blue inks are often pale
    col[cool&(b-g<=-12)]=3                       # green
    col[cool&(b-g>-12)]=4                        # blue, stone
    # hydrant dots and alarm boxes are strong red, not brick pink
    red=(r>140)&(g<90); del sm,mx,mn,lum,r,g,b,ok
    k=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
    mask=(col>0).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,k(5))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,k(13))
    mask=ndi.binary_fill_holes(mask) & ~((ndi.binary_fill_holes(mask)^(mask>0)) & (ndi.uniform_filter((~ink&(col==0)).astype(np.float32),15)>.8))
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,k(9))
    # notches: roof symbols and fire-wall ticks drawn on the edge are part of the building
    pad=big3(mask,cv2.MORPH_CLOSE,15)&cv2.dilate(ink.astype(np.uint8),k(3))
    mask=cv2.morphologyEx(cv2.morphologyEx(mask|pad,cv2.MORPH_CLOSE,k(7)),cv2.MORPH_OPEN,k(11))
    # bare paper joined to the outside never belongs to a building, whatever the gap filling did
    pl,pn=ndi.label(cv2.erode((~ink&(col==0)).astype(np.uint8),k(3))); ps=np.bincount(pl.ravel(),minlength=pn+1); ps[0]=0
    out=cv2.dilate((ps>6000)[pl].astype(np.uint8),k(3))
    mask=cv2.morphologyEx(mask&(1-out),cv2.MORPH_OPEN,k(9))
    lab,n=ndi.label(mask); area=np.bincount(lab.ravel(),minlength=n+1)
    rl=np.bincount(lab.ravel(),cv2.dilate(red.astype(np.uint8),k(5)).ravel(),n+1)
    keep=(area>1200)&(rl<.4*area); keep[0]=False
    if own is None:
        for q in np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]): keep[q]=False
    else: keep&=own(lab,n)
    if not keep.any(): return None
    mask=keep[lab]
    # colour per pixel: nearest coloured pixel, thin strips absorbed
    cf=col.ravel()[near(col>0)]; cf=np.where(mask,cf,0).astype(np.uint8)
    big=np.zeros_like(cf)
    for c in (1,2,3,4,5):
        m=cf==c
        if m.any(): big[big3(m.astype(np.uint8),cv2.MORPH_OPEN,9)>0]=c
    cf=np.where(mask,big.ravel()[near(big>0)],0)
    # ink components: structural if they reach the outline of the mask, or long
    zone=cv2.dilate(mask.astype(np.uint8),k(9))>0
    iz=ink&zone; il,m=ndi.label(iz,np.ones((3,3)))
    edge=zone&~(cv2.erode(mask.astype(np.uint8),k(7))>0)
    sl=ndi.find_objects(il); touch=np.bincount(il[edge],minlength=m+1); size=np.bincount(il.ravel(),minlength=m+1)
    struct=np.zeros(m+1,bool); dash=np.zeros(m+1,bool)
    for i,s in enumerate(sl,1):
        h=s[0].stop-s[0].start; w=s[1].stop-s[1].start; d=np.hypot(h,w)
        if d>75 or (touch[i]>10 and d>25): struct[i]=True
        elif d>=9 and size[i]>12:
            yy,xx=np.nonzero(il[s]==i); q=np.linalg.eigvalsh(np.cov(np.c_[xx,yy].T))
            if np.sqrt(max(q[0],0))<1.75 and np.sqrt(q[1])>3.2*np.sqrt(max(q[0],.1)): dash[i]=True
    barrier=struct[il]; use=barrier|dash[il]
    sk=skeletonize(use); nb=ndi.convolve(sk.astype(int),np.ones((3,3)),mode='constant')-1
    ends=[]
    inner=cv2.erode(mask.astype(np.uint8),k(5))>0
    for y,x in zip(*np.nonzero(sk&(nb==1)&inner)):
        path=[(y,x)]; seen={(y,x)}
        while len(path)<22:
            cy,cx=path[-1]; nx=[(cy+a,cx+c) for a in(-1,0,1) for c in(-1,0,1) if (a or c) and 0<=cy+a<H and 0<=cx+c<W and sk[cy+a,cx+c] and (cy+a,cx+c) not in seen]
            if len(nx)!=1 and len(path)>1: break
            if not nx: break
            path.append(nx[0]); seen.add(nx[0])
        if len(path)<7: continue
        p=np.array(path,float); v=p[0]-p[-1]; v/=np.hypot(*v)
        c=p.mean(0); resid=np.abs((p-c)@np.array([-v[1],v[0]])).max()
        if resid>1.8: continue
        ends.append((y,x,v[0],v[1],len(path),il[y,x]))
    E=np.array(ends,float).reshape(-1,6); joins=[]; cand=[]
    for i in range(len(E)):
        d=E[:,:2]-E[i,:2]; L=np.hypot(*d.T)
        for j in np.nonzero((L>2)&(L<190))[0]:
            if j<=i: continue
            u=d[j]/L[j]; a=np.degrees(np.arccos(np.clip([u@E[i,2:4],-u@E[j,2:4]],-1,1)))
            lat=max(np.sin(np.radians(a))*L[j]); short=min(E[i,4],E[j,4])
            lim=20 if L[j]<25 else 13 if L[j]<75 and short>=9 else 5 if short>=(12 if L[j]<75 else 21) else 0
            if max(a)<lim and lat<14:
                q=np.linspace(E[i,:2],E[j,:2],int(L[j])).astype(int)
                if mask[q[:,0],q[:,1]].mean()>.97 and barrier[q[3:-3,0],q[3:-3,1]].mean()<.05 if L[j]>8 else True: cand.append((L[j]+4*max(a),i,j))
    used=set()
    for c,i,j in sorted(cand):
        if i in used or j in used: continue
        used|={i,j}; joins.append((i,j))
    # keep a chain of dashes only if it is tied to a wall at some point
    par=list(range(m+1))
    def fd(a):
        while par[a]!=a: a=par[a]
        return a
    for i,j in joins: par[fd(int(E[i,5]))]=fd(int(E[j,5]))
    anch=collections.Counter()
    for q in range(1,m+1):
        if struct[q]: anch[fd(q)]+=1
    bar=barrier.astype(np.uint8)
    for q in np.nonzero(dash)[0]:
        if anch[fd(q)]: bar[sl[q-1]][il[sl[q-1]]==q]=1
    for i,j in joins:
        if anch[fd(int(E[i,5]))]: cv2.line(bar,(int(E[i,1]),int(E[i,0])),(int(E[j,1]),int(E[j,0])),1,3)
    # leftover loose ends that nearly reach a wall
    for i in set(range(len(E)))-used:
        y,x,vy,vx=E[i,:4]
        if not anch[fd(int(E[i,5]))]: continue
        for t in range(5,30):
            yy,xx=int(y+vy*t),int(x+vx*t)
            if not(0<=yy<H and 0<=xx<W): break
            if not mask[yy,xx] or (barrier[yy,xx]):
                cv2.line(bar,(int(x),int(y)),(xx,yy),1,3); break
    for p in cuts: cv2.polylines(bar,[np.array(p,np.int32)],False,1,5)
    cells=np.zeros((H,W),np.int32); nx=0
    for c in (1,2,3,4,5):
        free=mask&(cf==c)&(cv2.dilate(bar,np.ones((2,2),np.uint8))==0)
        l,q=ndi.label(free); l[l>0]+=nx; cells+=l; nx+=q
    a=np.bincount(cells.ravel(),minlength=nx+1); core=lmax(edt(cells>0),cells,nx+1)
    good=(a>500)&(core>7); good[0]=False
    mk=np.where(good[cells],cells,0); lut=np.zeros(nx+1,np.int32); lut[good]=np.arange(1,good.sum()+1); mk=lut[mk]
    gm=edt(mk==0)
    L=watershed(gm,mk,mask=mask)
    # --- region merging -------------------------------------------------------
    def pairs(L):
        out=collections.defaultdict(list)
        for A,B,off in((L[:,:-1],L[:,1:],(0,1)),(L[:-1],L[1:],(1,0))):
            yy,xx=np.nonzero((A!=B)&(A>0)&(B>0)); p,q=A[yy,xx],B[yy,xx]
            o=np.lexsort((np.maximum(p,q),np.minimum(p,q))); p,q,yy,xx=p[o],q[o],yy[o],xx[o]
            key=np.minimum(p,q).astype(np.int64)*100000+np.maximum(p,q); u,st=np.unique(key,return_index=True)
            for kk,y,x in zip(u,np.split(yy,st[1:]),np.split(xx,st[1:])): out[(int(kk//100000),int(kk%100000))].append((y,x))
        return {k:tuple(np.concatenate(t) for t in zip(*v)) for k,v in out.items()}
    P=pairs(L); N=L.max()+1; par=list(range(N)); ar=np.bincount(L.ravel(),minlength=N)
    Lf=L.astype(np.float32); wid=lmax(edt(cv2.erode(Lf,np.ones((3,3)))==cv2.dilate(Lf,np.ones((3,3)))),L,N)
    fat=cv2.dilate(bar,np.ones((5,5),np.uint8))
    sol={k:fat[y,x].mean() for k,(y,x) in P.items()}
    tri=set()
    for q,sq in enumerate(ndi.find_objects(L),1):
        cn=max(cv2.findContours((L[sq]==q).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)
        if len(cn)>30 and ar[q]/max(cv2.minEnclosingTriangle(cn)[0],1)>.8: tri.add(q)
    nb=collections.defaultdict(dict)
    for (a,b),(y,x) in P.items(): nb[a][b]=nb[b][a]=len(y)
    nx=0
    for t in sorted(tri):                          # X = stable: triangles that meet at one crossing
        grp=[q for q in nb[t] if q in tri]
        if len(grp)>=2:
            for q in grp: par[fd(q)]=fd(t)
            nx+=1
    for q in np.argsort(ar[1:])+1:                 # slivers and bare colour changes
        if wid[q]<22 and ar[q]>10*wid[q]**2:   # long strips only, small boxes stay
            for z in nb[q]:
                if sol[(min(q,z),max(q,z))]<.35 and fd(q)!=fd(z): par[fd(q)]=fd(z)
        if (ar[q]<900 or wid[q]<9) and fd(q)==q and nb[q]:
            o=max(nb[q],key=nb[q].get)
            if fd(o)!=q: par[q]=fd(o)
    root=np.array([fd(q) for q in range(N)]); u,inv=np.unique(root,return_inverse=True); L=inv.reshape(-1).astype(np.int32)[L]
    return L,cf,ink,bar
