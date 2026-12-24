"""CPU invariants for the added recurrent decoder and head interventions."""
import torch
from fit import JointTransformer
from feeding import FeedingGRU
from factor_train import NoFeedback
from search import Decoder
from head_ablation import mask_head, modules


def test_feeding():
    torch.manual_seed(42)
    net=FeedingGRU().eval()
    src=torch.tensor([[2,46,3,0],[2,11,45,3]])
    y=torch.tensor([[2,7,9],[2,9,10]])
    full=net(src,y)
    assert net.output.weight is net.embedding.weight
    torch.testing.assert_close(full[:1],net(src[:1,:3],y[:1]))
    memory,hidden=net.encode(src)
    _,_,w=net.decode(y,hidden,memory,src.eq(0),capture=True)
    assert w[0,:,-1].count_nonzero()==0
    torch.testing.assert_close(w.sum(-1),torch.ones_like(y,dtype=torch.float))
    zero=net(src,y,feed=False)
    torch.testing.assert_close(full[:,0],zero[:,0])
    assert (full[:,1:]-zero[:,1:]).abs().max()>.0001
    decoder=Decoder(net,src,2)
    ids=y.repeat_interleave(2,dim=0)
    ids[1::2,1]+=3
    for i in range(1,3):
        decoder.advance(ids[:,:i])
    order=torch.tensor([1,0,3,3])
    decoder.reorder(order)
    expected=net(src.repeat_interleave(2,dim=0),ids[order])[:,-1]
    torch.testing.assert_close(decoder.advance(ids[order]),expected)
    full.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_feedback_control():
    # The switch must cover teacher forcing and the one-token calls used at inference.
    torch.manual_seed(42)
    model = FeedingGRU().eval()
    torch.manual_seed(42)
    control = NoFeedback().eval()
    src = torch.tensor([[2, 25, 26, 3, 0], [2, 114, 110, 114, 3]])
    prefix = torch.tensor([[2, 455, 78, 12], [2, 75, 76, 7]])
    for a, b in zip(model.parameters(), control.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    full = control(src, prefix)
    torch.testing.assert_close(full, model(src, prefix, feed=False))
    decoder = Decoder(control, src, 1)
    for i in range(prefix.size(1)):
        torch.testing.assert_close(full[:, i], decoder.advance(prefix[:, :i+1]))
    for net, output in ((model, model(src, prefix)), (control, full)):
        output.square().mean().backward()
        feedback = net.cell.weight_ih.grad[:, net.embedding.embedding_dim:]
        assert (feedback.count_nonzero() == 0).item() == (net is control)
        assert net.key.weight.grad.count_nonzero() > 0


@torch.inference_mode()
def test_heads():
    torch.manual_seed(17)
    net=JointTransformer().eval()
    src=torch.tensor([[2,45,3,0],[2,49,22,3]])
    y=torch.tensor([[2,7,9],[2,9,10]])
    unmasked=net(src,y)
    for _,_,attn in modules(net):
        hook=mask_head(attn,2)
        try:
            masked=net(src,y)
            assert (masked-unmasked).abs().max()>.0001
            decoder=Decoder(net,src,1)
            incremental=torch.stack([decoder.advance(y[:,:i]) for i in range(1,4)],1)
            torch.testing.assert_close(masked,incremental,atol=2e-5,rtol=2e-5)
        finally:
            hook.remove()
        torch.testing.assert_close(unmasked,net(src,y),rtol=0,atol=0)


if __name__=='__main__':
    torch.set_num_threads(2)
    test_feeding()
    test_feedback_control()
    test_heads()
    print('OK: padding, feedback, beam reordering, gradients and 9 attention modules.')
