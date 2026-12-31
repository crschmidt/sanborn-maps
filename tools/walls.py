"""Pixel-edge polygons of one chunk -> polygons with straight walls and square-cut corners.
Shared walls stay shared: outlines are split into arcs where three areas meet, each arc is fitted once, then polygons are rebuilt."""
import numpy as np,shapely
from shapely.ops import linemerge,polygonize
from shapely.geometry import LineString
def dp(P,t):
    return np.array(LineString(P).simplify(t,preserve_topology=False).coords)
def line(Q):
    """robust line through edge points: centre, direction"""
    w=np.ones(len(Q))
    for _ in range(4):
        c=(Q*w[:,None]).sum(0)/w.sum(); d=Q-c; u=np.linalg.eigh((d*w[:,None]).T@d)[1][:,1]; e=np.abs(d@np.array([-u[1],u[0]])); w=1/np.maximum(e,1.)**1.5
    return c,u
def fit(A,closed,t=5.,short=17.,lim=16.):
    """A: dense arc vertices"""
    L=LineString(A); n=max(int(L.length/2),4); D=shapely.get_coordinates(L.interpolate(np.linspace(0,L.length,n+1)))
    D[1:-1]=(D[:-2]+2*D[1:-1]+D[2:])/4
    if closed:                       # start at a real corner
        i=np.argmax(((D-D.mean(0))**2).sum(1)); D=np.vstack([D[i:-1],D[:i+1]])
    S=dp(D,t)
    if len(S)<3 or (closed and len(S)<5): return S if len(S)>1 else A
    at=[0]
    for p in S[1:-1]: at.append(at[-1]+1+int(np.argmin(((D[at[-1]+1:]-p)**2).sum(1))))
    at.append(len(D)-1); E=[]
    for a,b in zip(at,at[1:]):
        l=np.hypot(*(D[b]-D[a])); k=max(int((b-a)*.18),1 if b-a>4 else 0); E.append([l,line(D[a+k:b-k+1]) if b-a-2*k>=3 else None,D[a],D[b]])
    m=len(E); long=[e[0]>=short and e[1] is not None for e in E]
    def cross(e,f,near):
        (c,u),(d,v)=e[1],f[1]; k=u[0]*v[1]-u[1]*v[0]
        if abs(k)<.35: return None
        q=d-c; p=c+u*((q[0]*v[1]-q[1]*v[0])/k); return p if np.hypot(*(p-near))<lim else None
    out=[] if closed else [D[0]]; i=0 if closed else 1; used=set()
    order=range(m) if closed else range(1,m)
    for i in order:                  # vertex between edge i-1 and i
        if i in used: continue
        e,f=E[i-1],E[i]; v=f[2]; nx=(i+1)%m
        if long[i-1] and long[i]: p=cross(e,f,v); out.append(v if p is None else p); continue
        if long[i-1] and not long[i] and (closed or i+1<m) and long[nx] and nx!=(i-1)%m:   # short chamfer between two walls
            p=cross(e,E[nx],(f[2]+f[3])/2)
            if p is not None: out.append(p); used.add(nx); continue
        out.append(v)
    if closed:
        if 0 in used and len(out)>3: out=out[1:]     # first vertex swallowed by the last chamfer
        out.append(out[0])
    else: out.append(D[-1])
    return np.array(out)
def straighten(G,**k):
    """G: {id: raw polygon}. returns {id: polygon}"""
    ids=list(G); g=np.array([G[i] for i in ids],object); U=shapely.unary_union(shapely.boundary(g)); M=linemerge(U) if U.geom_type!='LineString' else U; arcs=[]
    for a in getattr(M,'geoms',[M]):
        c=np.array(a.coords); q=fit(c,bool((c[0]==c[-1]).all()),**k); s=LineString(q)
        arcs.append(s if len(q)>1 and s.is_simple else a.simplify(6))
    F=list(polygonize(shapely.unary_union(arcs))); out={}
    if not F: return {i:G[i].simplify(6) for i in ids}
    F=np.array(F,object); T=shapely.STRtree(g); fi,gi=T.query(F,predicate='intersects'); w=shapely.area(shapely.intersection(F[fi],g[gi])); own={}
    for f,j,a in zip(fi,gi,w):
        if a>own.get(f,(0,0))[0]: own[f]=(a,j)
    by={}
    for f,(a,j) in own.items():
        if a>.45*F[f].area: by.setdefault(j,[]).append(F[f])
    for j,i in enumerate(ids):
        p=shapely.unary_union(by[j]) if j in by else None
        if p is not None and p.geom_type!='Polygon': p=max(getattr(p,'geoms',[p]),key=lambda q:q.area)
        b=g[j]; bad=p is None or not p.is_valid or shapely.area(shapely.symmetric_difference(p,b))>max(.12*b.area,260)
        out[i]=b.simplify(6) if bad else p; out.setdefault('bad',[]).append(bool(bad))
    return out
