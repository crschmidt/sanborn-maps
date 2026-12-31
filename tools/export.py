"""python export.py: work/buildings.pkl -> buildings.geojson (WGS84), totals.csv, web/parts.json and web/meta.json"""
import pickle,json,csv,os,numpy as np,shapely
from rasterio.warp import transform
from plan import *
KIND=dict(wood='Wood frame',brick='Brick',special='Special (green on the map)',stone='Stone',fireproof='Fireproof (tan on the map)'); MATS=list(KIND)
COLOR=dict(wood='#f7d95f',brick='#ee95a2',special='#5fae7f',stone='#7fbfd0',fireproof='#d9a56c'); FT2=10.7639
def rings(p,q=.5):
    o=[]                         # tenths of a metre: first point, then steps
    for r in [p.exterior,*p.interiors]:
        a=np.round(np.array(r.coords)[:-1]*q*PX/.05).astype(int); a=a[np.any(a!=np.roll(a,1,0),axis=1)]
        if len(a)<3: continue
        o.append(np.vstack([a[:1],np.diff(a,axis=0)]).ravel().tolist())
    return o
def total(name,l,**k):
    n=lambda r:float(r['v'].rstrip('B'))
    return dict(name=name,parts=len(l),ground=round(sum(r['area'] for r in l)*FT2),floor=round(sum(r['area']*n(r) for r in l)*FT2),**k)
def main():
    R=pickle.load(open('work/buildings.pkl','rb')); out=[]
    for r in R:
        k=2 if r['src']=='guess' else 1 if r['src']=='read' and r['c']<.8 else 0; g=rings(r['p'])
        if g: out.append([MATS.index(r['m']),k,r['v'],round(r['h']*10),round(r['spire']*10),*g])
    b=json.dumps(out,separators=(',',':')); open('web/parts.json','w').write(b)
    P=CFG['places']; lx,ly=transform('EPSG:4326',CFG['crs'],[p[1] for p in P],[p[2] for p in P])
    with rasterio.open(TIF) as d: w,h=d.width*PX,d.height*PX
    T=[total(KIND[m],[r for r in R if r['m']==m],color=COLOR[m]) for m in MATS]; T.sort(key=lambda t:-t['floor']); T.append(total('Total',R))
    json.dump(dict(W=w,H=h,tif=CFG['map'],mb=round(len(b)/1e6,1),parts=len(R),guessed=round(sum(r['src']=='guess' for r in R),-2),noted=sum(r['src']=='noted' for r in R),totals=T,
        places=[[p[0],round(x-X0),round(Y0-y),p[3]] for p,x,y in zip(P,lx,ly)]),open('web/meta.json','w'),indent=1)
    with open('totals.csv','w') as f:
        c=csv.writer(f,lineterminator='\n'); c.writerow(['construction','building_parts','ground_sq_ft','all_stories_sq_ft']); c.writerows([t['name'],t['parts'],t['ground'],t['floor']] for t in T)
    g=np.array([r['p'] for r in R]); c=shapely.get_coordinates(g); lo,la=transform(CFG['crs'],'EPSG:4326',(X0+c[:,0]*PX).tolist(),(Y0-c[:,1]*PX).tolist()); G=shapely.set_coordinates(g,np.round(np.c_[lo,la],7))
    with open('buildings.geojson','w') as f:
        f.write('{"type":"FeatureCollection","features":[\n'); f.write(',\n'.join('{"type":"Feature","properties":%s,"geometry":%s}'%(json.dumps(dict(id=i,group=r['b'],material=r['m'],stories=float(r['v'].rstrip('B')),basement=r['v'].endswith('B'),height_m=max(r['h'],r['spire']),spire=r['spire']>0,ground_sq_ft=round(r['area']*FT2),stories_source=r['src'],confidence=round(r['c'],2))),shapely.to_geojson(q)) for i,(r,q) in enumerate(zip(R,G)))); f.write('\n]}\n')
    for t in T: print(t['name'],t['parts'],t['ground'],t['floor'])
if __name__=='__main__': main()
