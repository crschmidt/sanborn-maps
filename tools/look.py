"""python look.py out x y span [x y span ...]  (metres from the map's top left): outlines over the map"""
import sys,glob,pickle,numpy as np,cv2
from plan import *
from shapely.geometry import box
def view(x,y,s,S=1000):
    X,Y,Z=int((x-s/2)/PX),int((y-s/2)/PX),int(s/PX); a=read(Y,X,Y+Z,X+Z)[...,::-1]; f=S/Z; a=cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA); w=box(X,Y,X+Z,Y+Z); n=0
    for g in glob.glob('work/parts/*.pkl'):
        for p in pickle.load(open(g,'rb')):
            if p['p'].intersects(w):
                n+=1
                for r in [p['p'].exterior,*p['p'].interiors]: cv2.polylines(a,[((np.array(r.coords)-[X,Y])*f).astype(np.int32)],True,dict(wood=(220,40,0),brick=(150,0,90),stone=(0,0,220),fireproof=(0,130,0),special=(0,0,0))[p['m']],2,cv2.LINE_AA)
    print(n); return a
if __name__=='__main__':
    v=list(map(float,sys.argv[2:])); cv2.imwrite(f'debug/{sys.argv[1]}.jpg',np.hstack([view(*v[i:i+3],S=int(2000//(len(v)//3))) for i in range(0,len(v),3)]))
