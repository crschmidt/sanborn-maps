"""Contact sheets of real map crops for parts that need reading by eye, and applying the answers.
work/eye/<sheet>.jpg with work/eye/<sheet>.json = the points of the parts shown, in order."""
import pickle,json,sys,os,numpy as np,cv2
from plan import *
os.makedirs('work/eye',exist_ok=True)
def crop(d,r,S,z=None):
    """whole part (z None) or a z-px window centred on the figure"""
    from rasterio.windows import Window
    x0,y0,x1,y1=r['p'].bounds
    if z is None: z=max(x1-x0,y1-y0)+24; c=((x0+x1)/2,(y0+y1)/2)
    else: c=r['at']
    z=int(max(z,90)); X,Y=int(c[0]-z/2),int(c[1]-z/2)
    a=np.moveaxis(d.read(window=Window(X,Y,z,z),boundless=True,fill_value=255),0,2)[...,::-1].copy()
    pts=[((np.array(q.coords)-[X,Y])).astype(np.int32) for q in [r['p'].exterior,*r['p'].interiors]]
    m=np.zeros(a.shape[:2],np.uint8); cv2.fillPoly(m,pts,1); a[m==0]=(a[m==0]*.35+255*.65).astype(np.uint8); cv2.polylines(a,pts,True,(210,60,0),max(1,z//S))
    return cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA if z>S else cv2.INTER_CUBIC)
def sheets(name,rows,S=104,cols=15,per=150,z=None):
    out=[]
    with rasterio.open(TIF) as d:
        for a in range(0,len(rows),per):
            q=rows[a:a+per]; o=np.full((-(-len(q)//cols)*(S+15),cols*(S+4),3),255,np.uint8)
            for i,r in enumerate(q):
                y,x=i//cols*(S+15),i%cols*(S+4); o[y+14:y+14+S,x:x+S]=crop(d,r,S,z); cv2.putText(o,str(i),(x+2,y+11),0,.42,(0,0,0),1,cv2.LINE_AA)
            n=f'{name}{a//per}'; cv2.imwrite(f'work/eye/{n}.jpg',o,[1,88]); json.dump([[*map(float,r['p'].representative_point().coords[0]),r['v'],r['src'],round(r['c'],2)] for r in q],open(f'work/eye/{n}.json','w')); out.append(n)
    return out
