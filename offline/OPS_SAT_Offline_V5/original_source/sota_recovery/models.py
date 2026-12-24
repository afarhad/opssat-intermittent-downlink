"""Supervised sequence/feature fusion classifiers for OPS-SAT segments."""
import torch
from torch import nn
from torch.nn import functional as F

class ResidualDilated(nn.Module):
    def __init__(self,features,dilation,dropout=.08):
        super().__init__()
        self.conv=nn.Conv1d(features,features,kernel_size=5,padding=2*dilation,dilation=dilation)
        self.norm=nn.GroupNorm(num_groups=8 if features%8==0 else 1,num_channels=features)
        self.out=nn.Conv1d(features,features,kernel_size=1)
        self.drop=nn.Dropout(dropout)
    def forward(self,x,gamma,beta):
        v=self.conv(x)
        v=F.gelu(self.norm(v)*(1+gamma.unsqueeze(-1))+beta.unsqueeze(-1))
        v=self.drop(self.out(v))
        return x+v

class FusionNet(nn.Module):
    """Two branches: complete-segment morphology and authors' engineered features.
    Channel-dependent FiLM, gated attention pooling, and tabular MLP.
    """
    def __init__(self,n_tab,n_channels=9,width=96,dropout=.18):
        super().__init__()
        self.embed=nn.Embedding(n_channels,24)
        self.stem=nn.Conv1d(4,width,kernel_size=9,padding=4)
        self.blocks=nn.ModuleList([ResidualDilated(width,d,dropout=.10) for d in (1,2,4,8)])
        self.film=nn.Linear(24,len(self.blocks)*2*width)
        self.pool_attention=nn.Conv1d(width,1,1)
        self.tab=nn.Sequential(nn.Linear(n_tab,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(dropout),
                               nn.Linear(192,128),nn.GELU(),nn.Dropout(dropout))
        self.head=nn.Sequential(nn.Linear(2*width+128+24,160),nn.GELU(),nn.Dropout(dropout),
                                nn.Linear(160,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,tab,wave,channels):
        emb=self.embed(channels.long())
        x=F.gelu(self.stem(wave))
        film=self.film(emb).reshape(-1,len(self.blocks),2,x.shape[1])
        for k, block in enumerate(self.blocks):
            x=block(x,film[:,k,0],film[:,k,1])
        weights=torch.softmax(self.pool_attention(x),dim=-1)
        pooled=(x*weights).sum(-1)
        maxpool=x.amax(dim=-1)
        tab=self.tab(tab)
        v=torch.cat([pooled,maxpool,tab,emb],dim=1)
        return self.head(v).squeeze(-1)


class FusionTransformer(nn.Module):
    """High-capacity supervised full-segment CNN + Transformer + tabular fusion.

    Unlike original EMCE next-observation forecasting, this model is trained
    directly on the provided training-segment anomaly labels.
    """
    def __init__(self,n_tab,n_channels=9,width=128,dropout=.15):
        super().__init__()
        self.embed=nn.Embedding(n_channels,24)
        self.stem=nn.Conv1d(4,width,kernel_size=9,padding=4)
        self.residual=nn.ModuleList([ResidualDilated(width,d,dropout) for d in (1,2,4)])
        self.film=nn.Linear(24,len(self.residual)*2*width)
        self.pos=nn.Parameter(torch.randn(1,128,width)*.01)
        enc=nn.TransformerEncoderLayer(d_model=width,nhead=8,dim_feedforward=512,
                                       dropout=dropout,activation='gelu',batch_first=True,
                                       norm_first=True)
        self.transformer=nn.TransformerEncoder(enc,num_layers=3,enable_nested_tensor=False)
        self.att=nn.Linear(width,1)
        self.tab=nn.Sequential(nn.Linear(n_tab,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),
                               nn.Linear(256,128),nn.GELU())
        self.head=nn.Sequential(nn.Linear(width*3+128+24,256),nn.GELU(),nn.Dropout(dropout),
                                nn.Linear(256,96),nn.GELU(),nn.Dropout(dropout),nn.Linear(96,1))
    def forward(self,tab,wave,channels):
        emb=self.embed(channels.long())
        x=F.gelu(self.stem(wave))
        film=self.film(emb).reshape(-1,len(self.residual),2,x.shape[1])
        for i,blk in enumerate(self.residual):
            x=blk(x,film[:,i,0],film[:,i,1])
        x=self.transformer(x.transpose(1,2)+self.pos)
        weights=torch.softmax(self.att(x),dim=1)
        context=(x*weights).sum(dim=1)
        average=x.mean(dim=1)
        peak=x.amax(dim=1)
        joined=torch.cat([context,average,peak,self.tab(tab),emb],dim=1)
        return self.head(joined).squeeze(-1)

class TabularMLP(nn.Module):
    def __init__(self,n_tab,dropout=.20):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n_tab,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(512,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(256,96),nn.GELU(),nn.Linear(96,1))
    def forward(self,tab,wave,channels):
        return self.net(tab).squeeze(-1)

class SegmentDataset(torch.utils.data.Dataset):
    def __init__(self,tab,wave,channel,y):
        self.tab=torch.as_tensor(tab,dtype=torch.float32)
        self.wave=torch.as_tensor(wave,dtype=torch.float32)
        self.channel=torch.as_tensor(channel,dtype=torch.int64)
        self.y=torch.as_tensor(y,dtype=torch.float32)
    def __len__(self):return len(self.y)
    def __getitem__(self,k):return self.tab[k],self.wave[k],self.channel[k],self.y[k]
