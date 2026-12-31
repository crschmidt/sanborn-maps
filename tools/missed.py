"""Coloured map areas that no traced part covers (1/8 scale)"""
import pickle,glob,numpy as np,cv2
from scipy import ndimage as ndi
from plan import *
lab=np.load('work/lab.npy',mmap_mode='r'); print('grid',lab.shape,'plan windows',len(pickle.load(open('work/plan.pkl','rb'))[1]),'done',len(glob.glob('work/parts/*.pkl')))
m=np.zeros(lab.shape,np.uint8)
for f in glob.glob('work/parts/*.pkl'):
    for p in pickle.load(open(f,'rb')): cv2.fillPoly(m,[(np.array(p['p'].exterior.coords)/F).astype(np.int32)],1)
c=np.asarray(lab)>0; left=ndi.binary_opening(c&(cv2.dilate(m,np.ones((5,5),np.uint8))==0),np.ones((3,3))); l,n=ndi.label(left); a=np.bincount(l.ravel())*(F*PX)**2; a[0]=0; o=np.argsort(-a)[:40]
print('coloured m2',c.sum()*(F*PX)**2,'uncovered blobs >20 m2',(a>20).sum(),'total m2',round(a[a>20].sum()))
s=ndi.find_objects(l); print([(round((s[i-1][1].start+s[i-1][1].stop)/2*F*PX),round((s[i-1][0].start+s[i-1][0].stop)/2*F*PX),round(a[i])) for i in o if a[i]>20])
