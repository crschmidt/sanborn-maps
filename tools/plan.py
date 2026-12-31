"""python plan.py: split the map into work windows -> work/plan.pkl, work/lab.npy
Patches of colour are found on a coarse copy. Each belongs to one 4000 px chunk, and a chunk's window grows to hold all
its patches, so no building is cut. Pale greens and blues need their own, looser rule or whole stone buildings are missed.
Run every tool from the city's folder: config.json there names the map."""
import json,os,pickle,numpy as np,rasterio,cv2
from rasterio.windows import Window
from scipy import ndimage as ndi
CFG=json.load(open('config.json')); TIF='work/map.tif'; C=4000; F=8; X0,Y0,PX=CFG['origin_x'],CFG['origin_y'],CFG['pixel_m']
def read(y0,x0,y1,x1):
    with rasterio.open(TIF) as d: return np.moveaxis(d.read(window=Window(x0,y0,x1-x0,y1-y0),boundless=True,fill_value=255),0,2)
def warm(a):
    mx,mn=a.max(0),a.min(0); m=((mx-mn)>.17*np.maximum(mx,1))&(mx>100)
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); m=cv2.dilate(m,np.ones((3,3),np.uint8))
    lab,n=ndi.label(m); own=np.zeros(n+1,np.int32)-1; win={}
    for i,s in enumerate(ndi.find_objects(lab),1):
        y0,y1,x0,x1=s[0].start*F,s[0].stop*F,s[1].start*F,s[1].stop*F
        if (y1-y0)*(x1-x0)<2500: continue
        c=((y0+y1)//2//C)*1000+(x0+x1)//2//C; own[i]=c; w=win.get(c,(1e9,1e9,0,0)); win[c]=(min(w[0],y0),min(w[1],x0),max(w[2],y1),max(w[3],x1))
    return lab.astype(np.int32),own,win
def cool(a,lab,own,win):
    m=((a[1]-a[0])>14)&(a.max(0)>100); m=ndi.binary_opening(m,np.ones((3,3))); m=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8))>0
    u,n=ndi.label(m|(lab>0)); own=list(own); nl=lab.max()
    for i,s in enumerate(ndi.find_objects(u),1):
        k=(u[s]==i); c=k&m[s]
        if c.sum()*(F*PX)**2<8: continue
        y0,y1,x0,x1=s[0].start*F,s[0].stop*F,s[1].start*F,s[1].stop*F; e=k&(lab[s]==0)
        o={int(own[v]) for v in np.unique(lab[s][k]) if v>0 and own[v]>=0} or {((y0+y1)//2//C)*1000+(x0+x1)//2//C}
        nl+=1; own.append(min(o)); lab[s][e]=nl
        if max(y1-y0,x1-x0)<=6000:                      # larger ones are rivers and ponds
            for q in o: w=win.get(q,(1e9,1e9,0,0)); win[q]=(min(w[0],y0),min(w[1],x0),max(w[2],y1),max(w[3],x1))
    return lab,np.array(own),win
if __name__=='__main__':
    os.makedirs('work',exist_ok=True)
    with rasterio.open(TIF) as d: a=d.read(out_shape=(3,d.height//F,d.width//F)).astype(np.int16)
    lab,own,win=cool(a,*warm(a)); np.save('work/lab.npy',lab); pickle.dump((own,win),open('work/plan.pkl','wb')); print(len(win),'chunks')
