"""parts + figure predictions -> work/buildings.pkl: one record per building part with stories, height, confidence"""
import pickle,glob,os,json,collections,re,numpy as np,shapely
from reader import CLS
from plan import *
def stories(v): return float(v.rstrip('B'))
def height(v,m):
    base=1.2 if v.endswith('B') else .6; s=stories(v); br=m in('brick','stone','fireproof'); n=int(s)
    return base+(4. if br else 3.2)+(n-1)*(3.3 if br else 3.)+(1.7 if s%1 else 0)
def main():
    R=[]; at={}
    for f in sorted(glob.glob('work/parts/*.pkl')):
        k=int(os.path.basename(f)[:-4])
        for i,p in enumerate(pickle.load(open(f,'rb'))):
            if not p['p'].is_valid: p['p']=max(getattr(p['p'].buffer(0),'geoms',[p['p'].buffer(0)]),key=lambda g:g.area)
            if p['p'].area<250: continue
            at[(k,i)]=len(R); R.append(dict(key=(k,i),m=p['m'],p=p['p'],v=None,c=0.,src='none',alt=None))
    # shoreline tint and paper stains: no inked outline, or a blue far paler than the stone colour
    D=pickle.load(open('work/edge.pkl','rb')); n0=len(R); R=[r for r in R if D[r['key']][0]>=.3 and not (r['m']=='stone' and D[r['key']][1]>178)]; print('dropped as water or stains',n0-len(R))
    # a building near a chunk edge can be traced twice: keep one copy
    g=np.array([r['p'] for r in R]); a,b=shapely.STRtree(g).query(g,predicate='intersects'); k=np.array([r['key'][0] for r in R]); m=(a<b)&(k[a]!=k[b]); a,b=a[m],b[m]
    A=shapely.area(g); I=shapely.area(shapely.intersection(g[a],g[b])); drop=set()
    for x,y,i in sorted(zip(a.tolist(),b.tolist(),I.tolist()),key=lambda t:-t[2]):
        if x in drop or y in drop or i<.5*min(A[x],A[y]): continue
        drop.add(y if A[y]<=A[x]*1.02 else x)
    R=[r for i,r in enumerate(R) if i not in drop]; print('duplicates dropped',len(drop))
    # blue ink is mottled: close the ragged pinholes it leaves in stone buildings
    st=[r for r in R if r['m']=='stone']
    for r in st:
        q=r['p'].buffer(14,join_style='mitre').buffer(-14,join_style='mitre'); q=max(getattr(q,'geoms',[q]),key=lambda g:g.area)
        r['p']=shapely.Polygon(q.exterior,[h for h in q.interiors if shapely.Polygon(h).area>8000])
    for i,r in enumerate(st):
        for o in st[:i]:
            if r['p'].intersects(o['p']):
                q=r['p'].difference(o['p']); r['p']=max(getattr(q,'geoms',[q]),key=lambda g:g.area)
    # letters such as the D of DANE HALL can punch small holes: fill those no other part sits in
    T=shapely.STRtree(np.array([r['p'].representative_point() for r in R]))
    for r in R:
        if r['p'].geom_type=='Polygon' and len(r['p'].interiors): r['p']=shapely.Polygon(r['p'].exterior,[h for h in r['p'].interiors if shapely.Polygon(h).area>2400 or len(T.query(shapely.Polygon(h),predicate='contains'))])
    R=[r for r in R if not (r['p'].is_empty or r['p'].geom_type!='Polygon' or r['p'].area<250)]; at={r['key']:i for i,r in enumerate(R)}
    z=np.load('work/pred.npz'); P=z['P']; fig=1-P[:,0]; cls=P[:,1:].argmax(1)+1; by=collections.defaultdict(list)
    for j in np.nonzero(fig>.35)[0]:
        q=at.get((int(z['K'][j]),int(z['I'][j])))
        if q is not None: by[q].append((float(P[j,cls[j]]),CLS[cls[j]],j))
    for q,l in by.items():
        l.sort(reverse=True); r=R[q]; r['c'],r['v'],r['j']=l[0]; r['at']=tuple(z['M'][l[0][2],:2]); r['src']='read'
        o=[(c,v) for c,v,_ in l[1:] if v!=r['v'] and c>.6]; r['alt']=o[0][1] if o else None
        # roof lines and ticks look like a 1, so any other clear figure beats it
        if r['v']=='1' and r['alt']: r['v'],r['alt']=r['alt'],None
    g=np.array([r['p'] for r in R]); T=T0=shapely.STRtree(g)
    # numbers read by eye win over the network
    E=dict(json.load(open('data/eye_answers.json'))) if os.path.exists('data/eye_answers.json') else {}
    pts=[(*map(float,k.split(',')),v) for k,v in E.items()]
    hit=dict(zip(*T.query(shapely.points([p[:2] for p in pts]),predicate='within')))
    for i,(_,_,v) in enumerate(pts):
        if i not in hit: continue
        r=R[hit[i]]; v=v.split('+')[0].strip('~?')
        if re.fullmatch(r'\d(\.5)?B?',v): r.update(v=v,c=1.,src='eye',alt=None)
        elif v=='-': r.update(v=None,c=0.,src='none',alt=None)
    a,b=T.query(g,predicate='intersects'); m=a<b; a,b=a[m],b[m]
    L=shapely.length(shapely.intersection(g[a],g[b])); ok=L>12; a,b,L=a[ok],b[ok],L[ok]
    par=list(range(len(R)))
    def fd(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    nb=collections.defaultdict(list)
    for x,y,l in zip(a.tolist(),b.tolist(),L.tolist()): par[fd(x)]=fd(y); nb[x].append((l,y)); nb[y].append((l,x))
    for i,r in enumerate(R): r['b']=fd(i); r['area']=r['p'].area*PX*PX
    # no figure: small bits are single storey, larger ones follow the neighbour they share most wall with
    un=[i for i,r in enumerate(R) if r['v'] is None]
    for _ in range(3):
        for i in un:
            r=R[i]
            if r['v']: continue
            if r['area']<14: r['v'],r['src']='1','guess'; continue
            n=[(l,R[y]['v']) for l,y in nb[i] if R[y]['v'] and R[y]['m']==r['m']]
            if n: r['v']=max(n)[1]; r['src']='guess'
    X=json.load(open('data/fixes.json')) if os.path.exists('data/fixes.json') else {}; X={k:X.get(k,[]) for k in('one_storey','strip','drop','wood')}
    at_=lambda ps:{int(i) for p in ps for i in T0.query(shapely.Point(p),predicate='within')}
    for i in at_(X['one_storey']): R[i].update(v='1',src='guess')   # no figure; one-storey shed
    for i in at_(X['strip']):   # shoreline tint stuck to a stable
        p=R[i]['p'].buffer(-40,join_style=2).buffer(40,join_style=2); p=max(getattr(p,'geoms',[p]),key=lambda q:q.area); R[i]['p']=p; R[i]['area']=p.area*PX*PX
    for r in R:
        if not r['v']: r['v'],r['src']='1','guess'
        r['h']=round(height(r['v'],r['m']),2); r['spire']=0
    # heights the map writes out in feet
    for q,(ft,w,*v) in (json.load(open('data/heights.json')) if os.path.exists('data/heights.json') else {}).items():
        for i in T0.query(shapely.Point(*map(float,q.split(','))),predicate='within'):
            r=R[i]; r['src']='noted'
            if w=='as': r['v']=v[0]; r['h']=round(height(ft,r['m']),2); continue   # '1=2': one story as tall as two
            h=ft*.3048
            if w=='spire': r['h'],r['spire']=round(h*.45,2),round(h,2)
            else: r['h']=round(h,2)
    # towers drawn inside a larger building: cut their outline out of it and add them as parts of their own
    gone=set()
    for t in (json.load(open('data/towers.json')) if os.path.exists('data/towers.json') else []):
        p=shapely.Polygon(t['corners']); near=sorted((int(i) for i in T0.query(p,predicate='intersects') if R[i]['p'].intersection(p).area>.02*p.area),key=lambda i:-R[i]['p'].intersection(p).area)
        if not near: print('tower off the map',t['name']); continue
        for i in near:
            g=R[i]['p'].difference(p); g=max(getattr(g,'geoms',[g]),key=lambda q:q.area) if not g.is_empty else g
            if g.area*PX*PX<3: gone.add(i)
            else: R[i]['p']=g; R[i]['area']=g.area*PX*PX
        b=dict(R[near[0]]); b.update(v=t.get('stories',b['v']),p=p,area=p.area*PX*PX,m=t['material'],src='noted',c=1.,alt=None,h=round(t['wall_ft']*.3048,2),spire=round(t['top_ft']*.3048,2) if t['top_ft']>t['wall_ft'] else 0); R.append(b)
    for i in at_(X['wood']): R[i]['m']='wood'; R[i]['h']=round(height(R[i]['v'],'wood'),2)
    d=at_(X['drop'])|gone; R=[r for i,r in enumerate(R) if i not in d]
    pickle.dump(R,open('work/buildings.pkl','wb')); n=len(R)
    print('src',collections.Counter(r['src'] for r in R)); print(n,'parts',len({r['b'] for r in R}),'groups; read',sum(r['src']=='read' for r in R),'guess',sum(r['src']=='guess' for r in R),'two figures',sum(r['alt'] is not None for r in R),'low conf',sum(r['src']=='read' and r['c']<.8 for r in R))
    print(collections.Counter(r['v'] for r in R).most_common()); print('unread by area m2',np.percentile([r['area'] for r in R if r['src']=='guess'],[10,50,90,99]).round())
if __name__=='__main__': main()
