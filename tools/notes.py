"""python notes.py <folder>: height lettering found by ocr.swift -> work/notes.json and numbered sheets work/eye/n*.jpg to check by eye
<folder> holds the crops and the reader's output, r*.tsv"""
import sys,glob,json,re,difflib,numpy as np,cv2
from plan import *
D=sys.argv[1]; C=json.load(open('work/notes_crops.json')); W=['SPIRE','TOWER','STEEPLE','EAVES','BELFRY','CUPOLA','DOME']; H=[]
for f in glob.glob(D+'/r*.tsv'):
    for l in open(f,errors='replace'):
        p=l.rstrip('\n').split('\t')
        if len(p)!=6: continue
        b=p[0][:-4]; t=int(p[1]); x,y=float(p[3]),float(p[4]); u,v={0:(x,y),90:(y,1-x),180:(1-x,1-y),270:(1-y,x)}[t]; M,w,h=C[b]; q=np.array(M)@[u*w,v*h,1]; s=p[5].upper()
        if re.search(r'P[O0]WER|SQU|EMPIRE|STEE[LR]|ORPHAN|TEMPLE|WATCHM|AVEN|TEVENS|TENEM',s) and 'TOWER' not in s: continue
        for a in re.findall(r"[A-Z]{4,}",s):
            m=difflib.get_close_matches(a,W,1,.72)
            if m: H.append((m[0],q[0],q[1],s,float(p[2]))); break
        else:
            if re.search(r"T[O0] ?E",s) and re.search(r'\d',s): H.append(('EAVES',q[0],q[1],s,float(p[2])))
O=[]
for w,x,y,s,c in sorted(H,key=lambda a:-a[4]):
    for o in O:
        if (o['w']=='EAVES')==(w=='EAVES') and np.hypot(o['x']-x,o['y']-y)<70: o['s'].append(s); break
    else: O.append(dict(w=w,x=round(x,1),y=round(y,1),s=[s]))
O.sort(key=lambda o:(o['w']=='EAVES',o['y'])); json.dump(O,open('work/notes.json','w')); S=300; Z=int(17/PX); K=6; os.makedirs('work/eye',exist_ok=True)
for a in range(0,len(O),36):
    q=O[a:a+36]; im=np.full((-(-len(q)//K)*(S+16),K*(S+4),3),255,np.uint8)
    for i,o in enumerate(q):
        c=cv2.resize(read(int(o['y'])-Z//2,int(o['x'])-Z//2,int(o['y'])+Z//2,int(o['x'])+Z//2),(S,S),interpolation=cv2.INTER_AREA)[...,::-1]; y,x=i//K*(S+16),i%K*(S+4); im[y+15:y+15+S,x:x+S]=c; cv2.putText(im,str(a+i),(x+2,y+12),0,.45,(0,0,0),1,cv2.LINE_AA)
    cv2.imwrite(f'work/eye/n{a//36}.jpg',im,[1,88])
for i,o in enumerate(O): print(i,o['w'],round(o['x']),round(o['y']),sorted(set(o['s']))[:4])
