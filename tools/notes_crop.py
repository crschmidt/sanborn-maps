"""python notes_crop.py <folder>: one squared-up crop per large building group, for ocr.swift"""
import sys,pickle,json,collections,numpy as np,cv2,shapely
cv2.setNumThreads(1)
from multiprocessing import Pool
from plan import *
OUT=sys.argv[1]; Z=1.5     # enlarge: small lettering reads better
def one(a):
    b,cx,cy,ang,w,h=a; r=int(np.hypot(w,h)/2)+8; im=read(int(cy)-r,int(cx)-r,int(cy)+r,int(cx)+r)
    M=cv2.getRotationMatrix2D((r,r),ang,Z); M[:,2]+=[w*Z/2-r,h*Z/2-r]
    cv2.imwrite(f'{OUT}/{b}.jpg',cv2.warpAffine(im,M,(int(w*Z),int(h*Z)),flags=cv2.INTER_CUBIC,borderValue=(255,)*3)[...,::-1],[1,90])
    N=cv2.invertAffineTransform(M); N[:,2]+=[int(cx)-r,int(cy)-r]      # crop pixel -> map pixel
    return b,N.tolist(),int(w*Z),int(h*Z)
if __name__=='__main__':
    R=pickle.load(open('work/buildings.pkl','rb')); G=collections.defaultdict(list)
    for r in R: G[r['b']].append(r)
    J=[]
    for b,l in G.items():
        L=[r for r in l if r['area']>=100]
        if len(l)>60: L=[r for r in l if r['area']>=150]          # long rows: go building by building
        if not L: continue
        T=L if len(l)>60 else [max(L,key=lambda r:r['area'])]
        for n,t in enumerate(T):
            q=np.array(t['p'].minimum_rotated_rectangle.exterior.coords)[:2]; d=q[1]-q[0]; ang=np.degrees(np.arctan2(d[1],d[0]))
            P=t['p'] if len(l)>60 else shapely.union_all([r['p'] for r in l]); u=np.radians(ang); X=shapely.get_coordinates(P)@np.array([[np.cos(u),-np.sin(u)],[np.sin(u),np.cos(u)]])
            lo,hi=X.min(0)-130,X.max(0)+130; m=(lo+hi)/2; c=np.array([[np.cos(u),-np.sin(u)],[np.sin(u),np.cos(u)]])@m; w,h=hi-lo
            if max(w,h)>4200: w,h=min(w,4200),min(h,4200)
            J.append((f'{b}_{n}',c[0],c[1],ang,w,h))
    print(len(J),'crops',round(sum(j[4]*j[5] for j in J)/1e6),'Mpx')
    with Pool(6) as p: json.dump({b:[M,w,h] for b,M,w,h in p.imap_unordered(one,J,chunksize=8)},open('work/notes_crops.json','w'))
