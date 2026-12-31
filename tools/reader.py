"""Small CNN that says which figure (if any) an ink cluster is. Rotation-invariant by augmentation.
Bags: only the part's story count is known, so the cluster that carries it is a latent choice."""
import torch,torch.nn as nn,torch.nn.functional as Fn,numpy as np,math
CLS=['none','1','1.5','2','2.5','3','3.5','4','5','6','1B','1.5B','2B','2.5B','3B','3.5B','4B','5B','4.5','4.5B']; IX={c:i for i,c in enumerate(CLS)}
dev='mps' if torch.backends.mps.is_available() else 'cpu'
class Net(nn.Module):
    def __init__(s):
        super().__init__(); L=[];c=1
        for d in(24,48,96,128): L+=[nn.Conv2d(c,d,3,padding=1),nn.GroupNorm(8,d),nn.ReLU(),nn.Conv2d(d,d,3,padding=1),nn.GroupNorm(8,d),nn.ReLU(),nn.MaxPool2d(2)];c=d
        s.f=nn.Sequential(*L); s.h=nn.Sequential(nn.Linear(128*16+2,192),nn.ReLU(),nn.Dropout(.4),nn.Linear(192,len(CLS)))
    def forward(s,x,e): return s.h(torch.cat([Fn.adaptive_avg_pool2d(s.f(x),4).flatten(1),e],1))
def rot(x,ang,sc=None,sh=None):
    n=len(x); a=torch.as_tensor(ang,dtype=torch.float32,device=x.device); s=torch.ones(n,device=x.device) if sc is None else sc; t=torch.zeros(n,2,device=x.device) if sh is None else sh
    M=torch.stack([torch.stack([a.cos()*s,-a.sin()*s,t[:,0]],1),torch.stack([a.sin()*s,a.cos()*s,t[:,1]],1)],1)
    return Fn.grid_sample(x,Fn.affine_grid(M,x.shape,align_corners=False),align_corners=False)
def aug(x):
    n=len(x); d=x.device
    x=rot(x,torch.rand(n,device=d)*2*math.pi,1+(torch.rand(n,device=d)-.5)*.3,(torch.rand(n,2,device=d)-.5)*.1)
    return (x*(.7+.6*torch.rand(n,1,1,1,device=d))+.05*torch.rand(n,1,1,1,device=d)*torch.randn_like(x)).clamp(0,1.2)
def ext(C): return torch.tensor([[min(c[5],60)/30-1,math.log(max(c[6],100))/3-3] for c in C],dtype=torch.float32)
def imgs(C): return Fn.avg_pool2d(torch.tensor(np.stack([c[4] for c in C]))[:,None].float(),2)
@torch.no_grad()
def predict(net,X,E,k=6,bs=2048):
    net.eval(); out=[]
    for i in range(0,len(X),bs):
        x=X[i:i+bs].to(dev); e=E[i:i+bs].to(dev); out.append(sum(net(rot(x,torch.full((len(x),),2*math.pi*j/k,device=dev)),e).softmax(1) for j in range(k)).cpu()/k)
    return torch.cat(out)
