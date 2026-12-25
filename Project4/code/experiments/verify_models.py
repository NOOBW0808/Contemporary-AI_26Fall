import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import torch
from data import load_data, metrics
from models import MODELS, make_model, matched_hidden

parser = argparse.ArgumentParser(description="Check model invariants on the Multi30k vocabulary.")
parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "multi30k")
args = parser.parse_args()
if not __debug__:
    parser.error("Run without -O to enable assertions")
torch.set_num_threads(4)
source, target, sets, meta = load_data(args.data.resolve())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x = torch.tensor([[2, 5, 6, 3, 0], [2, 7, 8, 9, 3]], device=device)
y = torch.tensor([[2, 8, 7, 3], [2, 9, 5, 3]], device=device)
budget = sum(p.numel() for p in make_model('rnn', len(source), len(target), 256, .2).parameters())
counts = {}
for name in MODELS:
    h = matched_hidden(name, len(source), len(target), budget)
    model = make_model(name, len(source), len(target), h, .2).to(device)
    count = sum(p.numel() for p in model.parameters())
    assert abs(count / budget - 1) <= .1, (name, count, budget)
    z = model(x, y)
    assert z.shape == (2, 4, len(target)) and z.isfinite().all()
    z.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        a = model(x, y)
        b = model(torch.nn.functional.pad(x, (0, 3)), y)
        assert torch.allclose(a, b, atol=2e-5), name
        if name in ('rnn_attention', 'transformer'):
            logits, att = model(x, y, return_attention=True)
            assert torch.allclose(a, logits, atol=2e-5)
            assert att.shape == (2,4,5) and att[0,:,-1].eq(0).all()
            assert torch.allclose(att.sum(-1), torch.ones_like(att[:,:,0]), atol=2e-5)
        future = y.clone(); future[:, 2:] = 10
        b = model(x, future)
        assert torch.allclose(a[:, :2], b[:, :2], atol=2e-5), ('future leakage', name)
        model.output.weight.zero_(); model.output.bias.fill_(-100); model.output.bias[3] = 100
        ids, weights = model.generate(x, 6)
        assert ids.shape == (2, 1) and ids.eq(3).all(), name
        if weights is not None:
            assert weights[0, :, -1].eq(0).all()
    counts[name] = {'parameters': count, 'hidden': h, 'budget_ratio': count / budget}
    del model
assert counts["rnn_narrow"]["hidden"] == counts["rnn_attention"]["hidden"]
assert counts["rnn_narrow"]["parameters"] < counts["rnn_attention"]["parameters"]
perfect = metrics(['a red dog runs fast .'], ['a red dog runs fast .'])
assert all(abs(v - 100) < 1e-8 for v in perfect.values()), perfect
assert abs(metrics(['a b'], ['a b c d'])['ROUGE-L'] - 200/3) < 1e-8
print(json.dumps(counts, indent=2))
print("Passed: parameter budgets, gradients, padding, causal mask, EOS and metrics.")
