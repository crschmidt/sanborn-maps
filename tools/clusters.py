"""python clusters.py  -> work/clu/<key>.npz : every ink cluster of every part, uint8 crops"""
import pickle,os,glob,sys,numpy as np,cv2
cv2.setNumThreads(1)
from multiprocessing import Pool
from plan import *; from glyphs import figures
def one(k):
    o=f'work/clu/{k}.npz'
    if os.path.exists(o): return 0
    P=pickle.load(open(f'work/parts/{k}.pkl','rb'))
    if not P: return 0
    b=np.array([p['p'].bounds for p in P]); x0,y0=np.floor(b[:,:2].min(0)).astype(int)-4; x1,y1=np.ceil(b[:,2:].max(0)).astype(int)+4
    im=read(int(y0),int(x0),int(y1),int(x1)); I=[];M=[];X=[]
    for i,p in enumerate(P):
        for f in figures(im,[np.array(r.coords) for r in [p['p'].exterior,*p['p'].interiors]],x0,y0): I.append(i);X.append((f[4]*200).astype(np.uint8));M.append((f[0],f[1],f[2],f[3],f[5],f[6]))
    np.savez_compressed(o,i=np.array(I,int),m=np.array(M,np.float32).reshape(-1,6),x=np.array(X,np.uint8).reshape(-1,84,84)); return len(I)
if __name__=='__main__':
    os.makedirs('work/clu',exist_ok=True); ks=[os.path.basename(f)[:-4] for f in glob.glob('work/parts/*.pkl')]; ks=[k for k in ks if not os.path.exists(f'work/clu/{k}.npz')]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as p: print(sum(p.imap_unordered(one,ks)),'clusters',len(ks),'chunks')
