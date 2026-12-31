"""python run_trace.py all | key key ...   -> work/parts/<key>.pkl, one list of parts per chunk"""
import sys,pickle,os,json,time,numpy as np,cv2,shapely
cv2.setNumThreads(1)
from multiprocessing import Pool
from shapely.geometry import shape
import shapely.affinity
from rasterio.features import shapes
from scipy import ndimage as ndi
from trace import trace
import walls
from plan import *
MAT={1:'wood',2:'brick',3:'special',4:'stone',5:'fireproof'}
CUTS=json.load(open('data/cuts.json')) if os.path.exists('data/cuts.json') else []   # walls added by hand, in map pixels
os.makedirs('work/parts',exist_ok=True); os.makedirs('work/raw',exist_ok=True); os.makedirs('debug',exist_ok=True)
OWN,WIN=pickle.load(open('work/plan.pkl','rb')); CO=np.load('work/lab.npy',mmap_mode='r')
def job(key,dbg=False):
    t=time.time(); out=f'work/parts/{key}.pkl'
    raw=f'work/raw/{key}.pkl'
    if os.path.exists(out) and os.path.exists(raw) and not dbg: return key,-1,0,None
    try:
        y0,x0,y1,x1=(int(v) for v in WIN[key]); y0-=48;x0-=48;y1+=48;x1+=48
        im=read(y0,x0,y1,x1); H,W=im.shape[:2]
        yi=np.clip((np.arange(H)+y0)//F,0,CO.shape[0]-1); xi=np.clip((np.arange(W)+x0)//F,0,CO.shape[1]-1)
        co=np.array(CO[yi[0]:yi[-1]+1,xi[0]:xi[-1]+1])[np.ix_(yi-yi[0],xi-xi[0])]
        def own(lab,n):
            k=np.zeros(n+1,bool)
            for i,s in enumerate(ndi.find_objects(lab),1):
                c=co[s][lab[s]==i]; c=c[c>0]
                if len(c): k[i]=OWN[np.bincount(c).argmax()]==key
                else: k[i]=((s[0].start+s[0].stop)//2+y0)//C*1000+((s[1].start+s[1].stop)//2+x0)//C==key
            return k
        cuts=[(np.array(p)-[x0,y0]).tolist() for p in CUTS]
        r=trace(im,cuts,own)
        if r is None: pickle.dump([],open(out,'wb')); return key,0,time.time()-t,None
        L,cf,ink,bar=r; G={}
        for g,v in shapes(L,mask=L>0):
            g=shape(g); v=int(v)
            if v not in G or g.area>G[v].area: G[v]=g
        ids=sorted(G); S=walls.straighten(G); P=np.array([S[i] for i in ids],object)
        sl=ndi.find_objects(L); res=[]
        os.makedirs('work/raw',exist_ok=True); pickle.dump({i:shapely.to_wkb(shapely.affinity.translate(G[i],x0,y0)) for i in ids},open(raw+'.tmp','wb')); os.replace(raw+'.tmp',raw)
        for i,p in zip(ids,P):
            if p.is_empty: continue
            if p.geom_type!='Polygon': p=max(p.geoms,key=lambda q:q.area)
            c=np.bincount(cf[sl[i-1]][L[sl[i-1]]==i],minlength=6)[1:]
            res.append(dict(key=key,n=i,m=MAT[int(c.argmax())+1],p=shapely.affinity.translate(p,x0,y0)))
        pickle.dump(res,open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
        if dbg:
            a=im[...,::-1].copy()
            for q in res: 
                for r_ in [q['p'].exterior,*q['p'].interiors]: cv2.polylines(a,[(np.array(r_.coords)-[x0,y0]).astype(np.int32)],True,(220,40,0),4)
            cv2.imwrite(f'debug/k{key}.jpg',a)
        return key,len(res),time.time()-t,None
    except Exception as e: import traceback; return key,-2,time.time()-t,traceback.format_exc()
if __name__=='__main__':
    dbg=sys.argv[1]!='all'; keys=sorted(WIN) if not dbg else [int(a) for a in sys.argv[1:]]
    if dbg: keys=[k for k in keys if k in WIN]
    n=0; t=time.time(); bad=[]
    with Pool(4,maxtasksperchild=20) as p:
        for i,(k,c,s,e) in enumerate(p.imap_unordered(__import__('functools').partial(job,dbg=dbg),keys)):
            if e: bad.append(k); print('FAIL',k,e[-600:],flush=True)
            n+=max(c,0)
            if dbg or i%10==0: print(i,k,c,round(s,1),'total',n,round(time.time()-t),flush=True)
    print('done',n,'failed',bad)
