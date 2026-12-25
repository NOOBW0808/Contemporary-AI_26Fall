"""Compare explicit blocks to PyTorch on the same parameters, masks and loss."""
import argparse
from pathlib import Path
import torch
from torch import nn
from controls import PostBlock
from fit import ROOT, save
from models import Transformer


def copy_attention(dst, src):
    with torch.no_grad():
        for attr in ["weight", "bias"]:
            getattr(dst, "in_proj_"+attr).copy_(torch.cat([getattr(m, attr) for m in (src.q,src.k,src.v)]))
        dst.out_proj.load_state_dict(src.out.state_dict())


def reference(layer, dim, hidden, pre):
    cls = nn.TransformerDecoderLayer if layer.cross_attn else nn.TransformerEncoderLayer
    ref = cls(dim, 4, hidden, dropout=0., batch_first=True, norm_first=pre).double()
    copy_attention(ref.self_attn, layer.self_attn)
    if layer.cross_attn:
        copy_attention(ref.multihead_attn, layer.cross_attn)
    for i, n in enumerate(layer.norms, 1):
        getattr(ref, f"norm{i}").load_state_dict(n.state_dict())
    ref.linear1.load_state_dict(layer.ffn[0].state_dict())
    ref.linear2.load_state_dict(layer.ffn[3].state_dict())
    return ref


def compare(pre, seed):
    torch.manual_seed(seed)
    net = Transformer(31, 37, dim=32, hidden=64, dropout=0.).double().eval()
    if not pre:
        for layer in [*net.encoder,*net.decoder]:
            layer.__class__ = PostBlock
    enc, dec = [[reference(m,32,64,pre) for m in stack] for stack in [net.encoder, net.decoder]]
    src = torch.tensor([[2,6,5,3,0,0],[2,11,8,4,7,3],[2,10,3,0,0,0]])
    tgt = torch.tensor([[2,7,3,0],[2,9,6,8],[2,3,0,0]])
    causal = torch.ones(4,4,dtype=torch.bool).triu(1)
    x = net.embed(src,net.src_emb)
    y = net.embed(tgt,net.tgt_emb)
    memory = x
    for layer in enc:
        memory = layer(memory,src_key_padding_mask=src.eq(0))
    memory = net.en_norm(memory)
    z = y
    for layer in dec:
        z = layer(z,memory,tgt_mask=causal,tgt_key_padding_mask=tgt.eq(0),memory_key_padding_mask=src.eq(0))
    expected = net.output(net.de_norm(z))
    actual = net(src,tgt)
    probe = torch.randn_like(actual).masked_fill(tgt.eq(0)[...,None],0.)
    inputs = (net.src_emb.weight, net.tgt_emb.weight)
    left = torch.autograd.grad((actual*probe).sum(), inputs)
    right = torch.autograd.grad((expected*probe).sum(), inputs)
    errors = {}
    for key, a, b in zip(("logits","src_grad","tgt_grad"),(actual,*left),(expected,*right)):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
        errors[key] = float((a-b).detach().abs().max())
    return dict(norm="pre" if pre else "post",seed=seed,max_abs=errors)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    rows = [compare(pre,s) for s in (42,43,44) for pre in (True,False)]
    if a.out:
        save(a.out,dict(rows=rows,torch=str(torch.__version__),device="cpu",dtype="float64",atol=1e-10,rtol=1e-10))
    print("6 checks passed. Maximum absolute errors:",{k:max(x["max_abs"][k] for x in rows) for k in rows[0]["max_abs"]})


if __name__=="__main__":
    main()
