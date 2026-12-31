"""python predict.py: read every ink cluster with the two trained nets -> work/pred.npz"""
import glob,os
from reader import *
def load():
    K=[];I=[];M=[];X=[]
    for f in sorted(glob.glob('work/clu/*.npz')):
        z=np.load(f); K+=[int(os.path.basename(f)[:-4])]*len(z['i']); I.append(z['i']);M.append(z['m']);X.append(z['x'])
    return np.array(K),np.concatenate(I),np.concatenate(M),np.concatenate(X)
if __name__=='__main__':
    K,I,M,X=load(); E=torch.tensor(np.c_[np.minimum(M[:,4],60)/30-1,np.log(np.maximum(M[:,5],100))/3-3],dtype=torch.float32); P=0
    for s in(1,2):
        net=Net().to(dev); net.load_state_dict(torch.load(f'data/reader{s}.pt',map_location=dev))
        P=P+torch.cat([predict(net,Fn.avg_pool2d(torch.tensor(X[a:a+8192])[:,None].float()/200,2),E[a:a+8192]) for a in range(0,len(X),8192)]).numpy()/2
    np.savez('work/pred.npz',K=K,I=I,M=M,P=P); print(len(K),dict(zip(CLS,np.bincount(P.argmax(1),minlength=len(CLS)).tolist())))
