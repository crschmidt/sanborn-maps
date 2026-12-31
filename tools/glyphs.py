"""Candidate figures inside a building part: clusters of ink that are not walls."""
import numpy as np,cv2
from scipy import ndimage as ndi
WIN=84
def figures(im,rings,ox,oy):
    """im: RGB window, rings: polygon rings in map px, returns [(cx,cy,w,h,crop)] with crop = WIN x WIN ink darkness"""
    r=[(np.array(q)-[ox,oy]) for q in rings]; a=r[0]
    x0,y0=np.maximum(np.floor(a.min(0)).astype(int)-2,0); x1,y1=np.ceil(a.max(0)).astype(int)+3
    sub=im[y0:y1,x0:x1]
    if min(sub.shape[:2])<8: return []
    m=np.zeros(sub.shape[:2],np.uint8); cv2.fillPoly(m,[np.round(q-[x0,y0]).astype(np.int32) for q in r],1)
    lum=sub.astype(np.float32).mean(2); d=np.clip((165-lum)/110,0,1); ink=(lum<128)
    inner=cv2.erode(np.pad(m,1),np.ones((3,3),np.uint8),iterations=4)[1:-1,1:-1]>0
    lab,n=ndi.label(ink&inner,np.ones((3,3)))
    if not n: return []
    E=cv2.distanceTransform(np.pad(m,1),cv2.DIST_L2,5)[1:-1,1:-1]
    keep=np.zeros(n+1,bool); box=[None]
    for i,s in enumerate(ndi.find_objects(lab),1):
        h=s[0].stop-s[0].start; w=s[1].stop-s[1].start; px=(lab[s]==i).sum(); box.append((s,h,w))
        keep[i]=px>=8 and max(h,w)<=62
    g=keep[lab]; fat=cv2.dilate(g.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    cl,k=ndi.label(fat,np.ones((3,3))); cl=np.where(g,cl,0); out=[]
    D=np.where(g,d,0).astype(np.float32)
    for i,s in enumerate(ndi.find_objects(cl,k),1):
        if s is None: continue
        h=s[0].stop-s[0].start; w=s[1].stop-s[1].start; L=max(h,w); px=(cl[s]==i).sum()
        if L<17 or L>84 or px<45: continue
        cy=(s[0].start+s[0].stop)/2; cx=(s[1].start+s[1].stop)/2; c=np.zeros((WIN,WIN),np.float32)
        yy,xx=np.nonzero(cl[s]==i); yy=yy+s[0].start; xx=xx+s[1].start
        v=yy-int(cy)+WIN//2; u=xx-int(cx)+WIN//2; ok=(v>=0)&(v<WIN)&(u>=0)&(u<WIN)
        c[v[ok],u[ok]]=D[yy[ok],xx[ok]]
        out.append((cx+x0+ox,cy+y0+oy,w,h,c,float(E[int(cy),int(cx)]),float(m.sum())))
    return out
def sheet(crops,tags,cols=26,size=68):
    rows=-(-len(crops)//cols); o=np.full((rows*(size+14),cols*(size+4)),255,np.uint8)
    for i,(c,t) in enumerate(zip(crops,tags)):
        y,x=i//cols*(size+14),i%cols*(size+4); o[y+13:y+13+size,x:x+size]=255-(cv2.resize(c,(size,size),interpolation=cv2.INTER_AREA)*235).astype(np.uint8)
        cv2.putText(o,str(t),(x+1,y+11),0,.4,110,1,cv2.LINE_AA)
    return o
