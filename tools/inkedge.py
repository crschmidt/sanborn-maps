"""For each part: share of its outline that has ink on it, and its median colour -> work/edge.pkl {(chunk,i):(ink,r,g,b)}"""
import pickle,glob,os,numpy as np,cv2
cv2.setNumThreads(1)
from multiprocessing import Pool
from plan import *
def one(k):
    P=pickle.load(open(f'work/parts/{k}.pkl','rb'))
    if not P: return {}
    b=np.array([p['p'].bounds for p in P]); x0,y0=np.floor(b[:,:2].min(0)).astype(int)-12; x1,y1=np.ceil(b[:,2:].max(0)).astype(int)+12
    im=read(int(y0),int(x0),int(y1),int(x1)); lum=im.mean(2); dk=cv2.dilate((lum<135).astype(np.uint8),np.ones((13,13),np.uint8)); o={}
    for i,p in enumerate(P):
        e=p['p'].exterior; n=max(int(e.length/4),8); q=np.array([e.interpolate(t,normalized=True).coords[0] for t in np.linspace(0,1,n,endpoint=False)]).astype(int)-[x0,y0]
        c=(p['p'].bounds); a=im[int(c[1])-y0:int(c[3])-y0+1,int(c[0])-x0:int(c[2])-x0+1]; m=np.zeros(a.shape[:2],np.uint8); cv2.fillPoly(m,[(np.array(e.coords)-[int(c[0]),int(c[1])]).astype(np.int32)],1); m=(m>0)&(a.mean(2)>130)
        o[(int(k),i)]=(float(dk[q[:,1],q[:,0]].mean()),*(np.median(a[m][::7],0).tolist() if m.sum()>30 else [0,0,0]))
    return o
if __name__=='__main__':
    D={}
    with Pool(4) as p:
        for o in p.imap_unordered(one,[os.path.basename(f)[:-4] for f in glob.glob('work/parts/*.pkl')]): D.update(o)
    pickle.dump(D,open('work/edge.pkl','wb')); print(len(D))
