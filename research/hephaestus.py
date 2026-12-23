"""Small reproducible V6 capacity and learning experiment, separate from mobile shaders."""
import json, time, statistics, torch
from torch.nn import functional as F
from astra_v6_model import PULSEDLSSV6ReconstructionNet

class V6Hephaestus(PULSEDLSSV6ReconstructionNet):
    """Two independent V6 experts, specializing in flat areas and edges."""
    def __init__(self):
        super().__init__(channels=40,blocks=8)
        self.edges=PULSEDLSSV6ReconstructionNet(channels=40,blocks=8)

    def forward_with_aux(self,low):
        smooth=super().forward_with_aux(low)
        edges=self.edges.forward_with_aux(low)
        luma=low.mean(1,keepdim=True)
        contrast=F.max_pool2d(luma,3,1,1)+F.max_pool2d(-luma,3,1,1)
        alpha=F.interpolate((contrast*3).clamp(0,1),scale_factor=2,mode='bilinear',align_corners=False)
        out=dict(smooth)
        for k in ('residual','confidence'):
            out[k]=torch.lerp(smooth[k],edges[k],alpha)
        out['prediction']=(out['bicubic_base']+out['residual']).clamp(0,1)
        out['edge_weight']=alpha
        return out

def samples(seed,n):
    g=torch.Generator().manual_seed(seed)
    img=F.interpolate(torch.rand(n,3,6,6,generator=g),size=(32,32),mode='bicubic',align_corners=False)
    x=torch.linspace(0,1,32)
    for _ in range(5):
        cx,cy,r=torch.rand(3,n,1,1,1,generator=g)
        mask=(x-cx)**2+(x[:,None]-cy)**2<(r*.3)**2
        img=torch.where(mask,torch.rand(n,3,1,1,generator=g),img)
    return F.avg_pool2d(img.clamp(0,1),2),img.clamp(0,1)

def pilot(model):
    train=samples(101,128)
    x,y=samples(202,32)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    for i in range(128):
        indices=[(i*4+j)%128 for j in range(4)]
        low,truth=[t[indices] for t in train]
        optimizer.zero_grad()
        loss=F.l1_loss(model(low),truth)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        score=-10*torch.log10(F.mse_loss(model(x),y)).item()
        z=torch.rand(1,3,64,64)
        assert model(z).shape==(1,3,128,128)
        times=[]
        for i in range(12):
            start=time.perf_counter()
            out=model(z)
            times.append((time.perf_counter()-start)*1000)
            assert torch.isfinite(out).all()
        return dict(parameters=sum(p.numel() for p in model.parameters()),psnr=score,cpu_ms=statistics.median(times[2:]))

if __name__=='__main__':
    torch.manual_seed(36)
    torch.set_num_threads(2)
    a=pilot(PULSEDLSSV6ReconstructionNet(channels=40,blocks=8))
    torch.manual_seed(36)
    net=V6Hephaestus()
    b=pilot(net)
    assert b['parameters']==2*a['parameters']
    print('V6 PILOT',a,b,flush=True)
    with open('comparison.json','w') as f:json.dump(dict(v6=a,hephaestus=b),f,indent=2)
    torch.save(net.state_dict(),'hephaestus-pilot.pt')
