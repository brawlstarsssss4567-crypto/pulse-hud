"""PULSE DLSS v6 candidate: compact adaptive multi-scale x2 reconstruction."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

PULSE_DLSS_V6_ARCHITECTURE_VERSION = 6
PULSE_DLSS_V6_ARCHITECTURE_NAME = "PULSEDLSSV6ReconstructionNet-x2"

class V6FrequencyStem(nn.Module):
    def __init__(self):
        super().__init__()
        sx=torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8.0
        sy=sx.t().contiguous()
        lap=torch.tensor([[0.,1.,0.],[1.,-4.,1.],[0.,1.,0.]])/4.0
        self.register_buffer("kernels",torch.stack((sx,sy,lap),0).unsqueeze(1).repeat(3,1,1,1),persistent=False)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or min(x.shape[-2:])<1: raise ValueError("PULSE v6 expects a non-empty NCHW RGB tensor.")
        cues=F.conv2d(F.pad(x,(1,1,1,1),mode="replicate"),self.kernels.to(dtype=x.dtype),groups=3)
        return torch.cat((x,cues),dim=1)

class V6ChannelGate(nn.Module):
    def __init__(self,c):
        super().__init__(); h=max(4,c//8)
        self.pool=nn.AdaptiveAvgPool2d(1); self.reduce=nn.Conv2d(c,h,1); self.expand=nn.Conv2d(h,c,1)
        nn.init.zeros_(self.expand.weight); nn.init.zeros_(self.expand.bias)
    def forward(self,x):
        logits=self.expand(F.leaky_relu(self.reduce(self.pool(x)),0.1))
        return x*(2.0*torch.sigmoid(logits))

class V6AdaptiveKernelBlock(nn.Module):
    """Learn a per-image blend of local and dilated depthwise context."""
    def __init__(self,c):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(c,c,3,padding=1,groups=c),nn.Conv2d(c,c,1),nn.LeakyReLU(0.1))
        self.context=nn.Sequential(nn.Conv2d(c,c,3,padding=2,dilation=2,groups=c),nn.Conv2d(c,c,1),nn.LeakyReLU(0.1))
        h=max(4,c//8)
        self.selector=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,h,1),nn.LeakyReLU(0.1),nn.Conv2d(h,2,1))
        nn.init.zeros_(self.selector[-1].weight); nn.init.zeros_(self.selector[-1].bias)
        self.fusion=nn.Conv2d(c*2,c,1); self.gate=V6ChannelGate(c)
    def forward(self,x):
        w=torch.softmax(self.selector(x),dim=1)
        pair=torch.cat((self.local(x)*w[:,0:1],self.context(x)*w[:,1:2]),dim=1)
        return x+0.15*self.gate(self.fusion(pair)),w

class V6PyramidContext(nn.Module):
    """Fuse native, half-, quarter- and global-resolution evidence."""
    def __init__(self,c):
        super().__init__()
        self.projections=nn.ModuleList(nn.Sequential(nn.Conv2d(c,c,3,padding=1,groups=c),nn.Conv2d(c,c,1),nn.LeakyReLU(0.1)) for _ in range(3))
        h=max(4,c//8)
        self.selector=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,h,1),nn.LeakyReLU(0.1),nn.Conv2d(h,4,1))
        nn.init.zeros_(self.selector[-1].weight); nn.init.zeros_(self.selector[-1].bias)
        self.fusion=nn.Conv2d(c,c,1); self.gate=V6ChannelGate(c)
    def forward(self,x):
        h,w=x.shape[-2:]; ctx=[x]
        for div,proj in zip((2,4,max(h,w)),self.projections):
            size=(max(1,(h+div-1)//div),max(1,(w+div-1)//div))
            pooled=proj(F.adaptive_avg_pool2d(x,size))
            ctx.append(F.interpolate(pooled,size=(h,w),mode="bilinear",align_corners=False))
        weights=torch.softmax(self.selector(x),dim=1); fused=torch.zeros_like(x)
        for i,item in enumerate(ctx): fused=fused+item*weights[:,i:i+1]
        return x+0.1*self.gate(self.fusion(fused)),weights

class V6ImageConditioner(nn.Module):
    def __init__(self,c):
        super().__init__(); h=max(8,c//4)
        self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,h,1),nn.LeakyReLU(0.1),nn.Conv2d(h,c*2,1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        scale,bias=self.net(x).chunk(2,dim=1)
        return x*(1.0+0.1*torch.tanh(scale))+0.1*torch.tanh(bias)

class PULSEDLSSV6ReconstructionNet(nn.Module):
    """Image-conditioned adaptive multi-scale x2 reconstruction candidate."""
    ARCHITECTURE_VERSION=PULSE_DLSS_V6_ARCHITECTURE_VERSION
    ARCHITECTURE_NAME=PULSE_DLSS_V6_ARCHITECTURE_NAME
    TRAINING_ENGINE_NAME="PULSE DLSS v6 Spatial Candidate"
    def __init__(self,channels=32,blocks=6):
        super().__init__()
        if isinstance(channels,bool) or not isinstance(channels,int) or channels<8: raise ValueError("channels must be an integer >= 8.")
        if isinstance(blocks,bool) or not isinstance(blocks,int) or not 1<=blocks<=12: raise ValueError("blocks must be an integer in [1, 12].")
        self.architecture_config={"channels":channels,"blocks":blocks}; self.gradient_checkpointing=False
        self.frequency=V6FrequencyStem(); self.stem=nn.Conv2d(12,channels,3,padding=1)
        self.conditioner=V6ImageConditioner(channels)
        self.blocks=nn.ModuleList(V6AdaptiveKernelBlock(channels) for _ in range(blocks))
        self.block_fusion=nn.Conv2d(channels*blocks,channels,1); self.context=V6PyramidContext(channels)
        self.body_tail=nn.Conv2d(channels,channels,3,padding=1)
        self.upsample=nn.Sequential(nn.Conv2d(channels,channels*4,3,padding=1),nn.PixelShuffle(2),nn.LeakyReLU(0.1))
        self.refine=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,groups=channels),nn.Conv2d(channels,channels,1),nn.LeakyReLU(0.1))
        self.detail_head=nn.Conv2d(channels,3,3,padding=1); self.confidence_head=nn.Conv2d(channels,1,3,padding=1)
        nn.init.zeros_(self.detail_head.weight); nn.init.zeros_(self.detail_head.bias)
        nn.init.zeros_(self.confidence_head.weight); nn.init.zeros_(self.confidence_head.bias)
    def set_gradient_checkpointing(self,enabled): self.gradient_checkpointing=bool(enabled)
    def forward_with_aux(self,low):
        if not isinstance(low,torch.Tensor) or low.ndim!=4 or low.shape[1]!=3: raise ValueError("PULSE v6 expects an NCHW RGB tensor.")
        if min(low.shape[-2:])<1 or not low.is_floating_point(): raise ValueError("PULSE v6 requires positive dimensions and floating-point input.")
        if low.device.type=="cpu" and not torch.isfinite(low).all(): raise ValueError("PULSE v6 input contains non-finite values.")
        base=F.interpolate(low,scale_factor=2.0,mode="bicubic",align_corners=False)
        shallow=F.leaky_relu(self.stem(self.frequency(low)),0.1); conditioned=self.conditioner(shallow)
        features=conditioned; snapshots=[]; kernel_weights=[]
        for block in self.blocks:
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                features,weights=checkpoint(block,features,use_reentrant=False)
            else: features,weights=block(features)
            snapshots.append(features); kernel_weights.append(weights)
        aggregated=self.block_fusion(torch.cat(snapshots,dim=1)); context,scale_weights=self.context(aggregated)
        features=self.upsample(self.refine(conditioned+self.body_tail(context)))
        confidence=torch.sigmoid(self.confidence_head(features))
        residual=0.1*confidence*self.detail_head(features)
        prediction=torch.clamp(base+residual,0.0,1.0)
        return {"prediction":prediction,"bicubic_base":base,"residual":residual,"confidence":confidence,
                "scale_weights":scale_weights,"kernel_weights":torch.stack(kernel_weights,dim=1)}
    def forward(self,low): return self.forward_with_aux(low)["prediction"]
