"""python train.py [--test]: train the number reader on data/labels.npz -> data/reader1.pt, data/reader2.pt
--test holds out a fifth of the labeled building parts, reports how many it gets right, and saves nothing."""
import sys,random
from reader import *
def data():
    z=np.load('data/labels.npz'); X=Fn.avg_pool2d(torch.tensor(z['x'])[:,None].float()/200,2)
    E=torch.tensor(np.c_[np.minimum(z['edge'],60)/30-1,np.log(np.maximum(z['size'],100))/3-3],dtype=torch.float32); return X,E,torch.tensor([IX[c] for c in z['label']]),z['group']
def fit(X,E,Y,steps=2200,seed=1,lr=2e-3):
    torch.manual_seed(seed); net=Net().to(dev); o=torch.optim.AdamW(net.parameters(),lr,weight_decay=1e-3); s=torch.optim.lr_scheduler.OneCycleLR(o,lr,total_steps=steps)
    n=torch.bincount(Y,minlength=len(CLS)).float(); w=(1/n.clamp(min=1).sqrt())[Y]; w[Y==0]*=3; Xd,Ed,Yd=X.to(dev),E.to(dev),Y.to(dev); net.train()
    for i in range(steps):
        q=torch.multinomial(w,128,replacement=True).to(dev); l=Fn.cross_entropy(net(aug(Xd[q]),Ed[q]),Yd[q],label_smoothing=.03); o.zero_grad(); l.backward(); o.step(); s.step()
    return net
if __name__=='__main__':
    X,E,Y,G=data()
    if '--test' in sys.argv:
        g=sorted(set(G)); random.Random(7).shuffle(g); m=torch.tensor(np.isin(G,g[:len(g)//5])); net=fit(X[~m],E[~m],Y[~m]); p=predict(net,X[m],E[m]); y=Y[m]; h=p.argmax(1); c=p.max(1).values; r=h==y
        print(f'held out {len(y)}: numbers {(r&(y>0)).sum()}/{(y>0).sum()}, not numbers {(r&(y==0)).sum()}/{(y==0).sum()}, when sure (>.8) {(r&(c>.8)).sum()}/{(c>.8).sum()}')
    else:
        for s in(1,2): torch.save(fit(X,E,Y,seed=s).state_dict(),f'data/reader{s}.pt'); print('net',s)
