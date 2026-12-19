"""Run with python code/extension/test_search.py, no data or network needed."""
import unittest

import torch
from fit import BOS, EOS, PAD, JointTransformer
from models import RNN, Transformer
from search import Decoder, consensus, rerank, search


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.x = torch.tensor([[2, 4, 5, 3, 0], [2, 6, 8, 7, 3]])
        self.y = torch.tensor([[2, 9, 6], [2, 8, 12]])
        self.net = JointTransformer(dim=32, ff=64, layers=2).eval()

    @torch.no_grad()
    def test_invariants(self):
        m = self.net
        out = m(self.x, self.y)
        self.assertIs(m.src_emb.weight, m.output.weight)
        self.assertIs(m.src_emb.weight, m.tgt_emb.weight)
        noisy = self.y.clone()
        noisy[:, -1] = 15
        torch.testing.assert_close(out[:, :-1], m(self.x, noisy)[:, :-1])
        torch.testing.assert_close(out, m(torch.nn.functional.pad(self.x, (0, 3)), self.y))
        z, att = m(self.x, self.y, return_attention=True)
        torch.testing.assert_close(out, z, atol=1e-5, rtol=1e-5)
        self.assertTrue(att[0, :, -1].eq(0).all())

    @torch.no_grad()
    def test_duplicate_parents(self):
        for net in [self.net, Transformer(16, 16, dim=32, hidden=64).eval(),
                    RNN(16, 16, "rnn_attention", dim=16, hidden=32).eval()]:
            d = Decoder(net, self.x, 3)
            batch = self.x.repeat_interleave(3, 0)
            prefix = torch.full((6, 1), BOS)
            reorder = torch.tensor([2, 2, 0, 4, 3, 4])
            for i in range(5):
                expected = net(batch, prefix)[:, -1]
                torch.testing.assert_close(d.advance(prefix), expected, atol=1e-5, rtol=1e-5)
                d.reorder(reorder)
                prefix = torch.cat((prefix[reorder], torch.randint(4, 16, (6, 1))), 1)

    @torch.no_grad()
    def test_cache_search_and_batch(self):
        net = Transformer(16, 16, dim=32, hidden=64).eval()
        fast = search([net], self.x, 4, 8)
        slow = search([net], self.x, 4, 8, cached=False)
        for a, b in zip(fast, slow):
            torch.testing.assert_close(a, b)
        pair = search([net, net], self.x, 4, 8)
        for a, b in zip(fast, pair):
            torch.testing.assert_close(a, b)
        for i in range(2):
            single = search([net], self.x[i:i+1], 4, 8)
            torch.testing.assert_close(fast[1][i], single[1][0])
            self.assertEqual(fast[0][i, 0, :fast[2][i, 0]].tolist(),
                             single[0][0, 0, :single[2][0, 0]].tolist())

    @torch.no_grad()
    def test_stopping(self):
        net = RNN(16, 16, dim=16, hidden=32).eval()
        net.output.weight.zero_()
        net.output.bias.zero_()
        net.output.bias[[PAD, BOS, EOS]] = torch.tensor([12., 11., 10.])
        ids, _, lengths = search([net], self.x, 3, 6)
        self.assertTrue(ids[:, 0].eq(EOS).all())
        self.assertTrue(lengths[:, 0].eq(1).all())

    def test_rerank(self):
        texts = ["road", "a red dog", "a red dog runs"]
        self.assertNotEqual(consensus(texts, [-1., -1.01, -1.02]), 0)
        hyps = (torch.tensor([[[7, EOS, EOS], [8, 9, 10]]]),
                torch.tensor([[-2., -2.05]]), torch.tensor([[2, 3]]))
        out = rerank(hyps, str, ["beam", "lp0", "lp1.4"])
        self.assertEqual(out, {"beam": ["[7]"], "lp0": ["[7]"], "lp1.4": ["[8, 9, 10]"]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
