"""Independent PyTorch oracles. Never import this module from a submission."""
import torch

# S, topk, page size, mode, row padding, lengths
TOP = [
    (537,512,64,0,0,[0,1,511,512,513,529]),
    (1039,512,64,0,0,[1031,777,513]),
    (2089,2048,1,0,0,[0,2048,2049,2081]),
    (2089,2048,1,1,0,[0,1,2048,2081]),
    (29,4,4,0,0,[17,21]),
    (47,8,1,1,11,[0,17,41]),
    (16387,512,64,0,0,[16384]),
    (32779,512,64,0,0,[32768,32761,30000,28672,24576,16384,8192,512]),
    (32771,2048,1,0,0,[32768]),
    (65543,2048,1,0,0,[65536,60001,49152,32768]),
    (65539,2048,1,1,0,[65536]),
    (32779,2048,1,1,17,[32768,32763,30000,28672,24576,16384,2048,0]),
]
# M, E, K, N, topk. Odd case IDs are FP16, even BF16.
MOE = [
    (1,32,16,8,6), (3,32,17,13,6), (3,32,32,16,8),
    (9,64,32,16,8), (9,64,33,17,10), (17,64,64,32,10),
    (1,64,4096,1024,8), (16,128,4096,1024,8), (8,256,2048,512,6),
    (64,256,2048,1024,6), (16,256,4096,1024,10), (256,256,2048,512,10),
]


def top_inputs(case, pattern="random"):
    s, k, p, mode, pad, lens = case
    b = len(lens)
    starts = [min(s-l, i+1) for i,l in enumerate(lens)]
    scores = torch.full((b,s+pad), 1e20)[:, :s]
    for i,(a,l) in enumerate(zip(starts,lens)):
        v = scores[i,a:a+l]
        if pattern == "random":
            v.normal_()
        elif pattern == "ties":
            v.random_(-3, 0)
            v[-1:] = 4
        elif pattern == "bits":
            v.copy_(torch.tensor([-0.,0.,-1.,1.,1.+2**-23,-1.-2**-23]).repeat(l//6+1)[:l])
        elif pattern == "cluster":
            v.copy_(1.0 + torch.arange(l,dtype=torch.float32)*2**-23)
        elif pattern in ("cross", "tiny", "outlier", "ceiling", "reverse"):
            base = 0x7f7fffff-l if pattern == "ceiling" else 0x3f800000-l//2
            bits = torch.arange(l,dtype=torch.int32)
            if pattern == "tiny":
                bits = bits.remainder(313)
            v.copy_((bits+base).view(torch.float32))
            if pattern in ("reverse", "outlier"):
                v.neg_()
            if pattern == "outlier":
                v[1::13] = torch.finfo(torch.float32).max
                v[2::17] = -torch.finfo(torch.float32).max
        elif pattern == "signed":
            v.copy_(torch.randint(-2139095039,2139095040,(l,),dtype=torch.int32).view(torch.float32).nan_to_num_())
        elif pattern == "negative":
            v.uniform_(-4.,-0.01)
        else:
            v.fill_(-2.)
    pages = (max(lens)+p-1)//p if not mode else 1
    table = torch.stack([torch.randperm(pages,dtype=torch.int32)+13 for _ in lens])
    offsets = torch.arange(b,dtype=torch.int32)*100000+123
    (table if mode else offsets).fill_(-99)
    return (scores,torch.tensor(lens,dtype=torch.int32),table,offsets,
            torch.tensor(starts,dtype=torch.int32),torch.full((b,k),-77,dtype=torch.int32),k,p,mode)


def top_ref(scores,lens,table,offsets,starts,out,k,p,mode):
    out.fill_(-1)
    for b,l in enumerate(lens.tolist()):
        a = int(starts[b])
        raw = torch.topk(scores[b,a:a+l], min(k,l),sorted=False).indices
        out[b,:len(raw)] = raw+offsets[b] if mode else table[b,raw//p]*p+raw%p
    return out


def check_top(scores,lens,table,offsets,starts,out,k,p,mode):
    for b,l in enumerate(lens.tolist()):
        n = min(k,l)
        assert (out[b,n:] == -1).all(), ("padding",b)
        if not n:
            continue
        ids = out[b,:n].long()
        if mode:
            raw = ids-offsets[b]
        else:
            pages, order = table[b,:(l+p-1)//p].long().sort()
            pos = torch.searchsorted(pages,ids//p)
            assert (pos<len(pages)).all() and (pages[pos]==ids//p).all(), ("page",b)
            raw = order[pos]*p+ids%p
        assert ((raw>=0)&(raw<l)).all() and raw.unique().numel()==n, ("indices",b)
        a = int(starts[b])
        v = scores[b,a:a+l]
        threshold = v.kthvalue(l-n+1).values
        assert (v[raw]>=threshold).all() and (v[raw]>threshold).sum()==(v>threshold).sum(), ("threshold",b)


def moe_inputs(i,device,pattern="random"):
    m,e,k,n,t = MOE[i-1]
    dtype = torch.float16 if i%2 else torch.bfloat16
    def normal(*shape):
        return torch.empty(shape,dtype=dtype,device=device).normal_()
    x = normal(m,k)
    w1 = normal(e,2*n,k).mul_(k**-0.5)
    w2 = normal(e,k,n).mul_(n**-0.5)
    logits = torch.randn(m,e,device=device)
    bias = torch.randn(e,device=device)*0.04
    if pattern == "negative":
        bias.copy_(torch.arange(e,device=device)*2-2*e-2)
    elif pattern == "peaks":
        logits.zero_()
        bias.copy_(torch.arange(e,device=device)//2)
    return x,w1,w2,logits,bias,torch.full_like(x,float("nan")),t,8,4,1.


def routing(logits,bias,t,g,h,scale):
    s = logits.sigmoid()
    c = (s+bias).view(len(s),g,-1)
    groups = c.topk(2).values.sum(-1).topk(h).indices
    mask = torch.zeros_like(c[:,:,0],dtype=torch.bool).scatter_(1,groups,True)
    ids = c.masked_fill(~mask[:,:,None],-torch.inf).flatten(1).topk(t).indices
    weights = s.gather(1,ids)
    return ids, weights/weights.sum(1,keepdim=True)*scale


def moe_ref(x,w1,w2,logits,bias,out,t,g,h,scale):
    ids,weights = routing(logits,bias,t,g,h,scale)
    acc = torch.zeros_like(x,dtype=torch.float32)
    for m,row in enumerate(ids.tolist()):
        for j,e in enumerate(row):
            gate,up = (x[m].float() @ w1[e].float().T).chunk(2)
            z = torch.nn.functional.silu(gate)*up
            acc[m] += weights[m,j]*(z @ w2[e].float().T)
    return out.copy_(acc)
