"""BiGRU, Bahdanau scoring, Luong input feeding, shared BPE embeddings."""
import torch
from torch import nn
from fit import VOCAB, PAD, EOS, BOS


class FeedingGRU(nn.Module):
    """The beam state packs [decoder state, previous attentional output] on axis 2."""
    def __init__(self, dim=256, enc=400, hidden=592, drop=.2):
        super().__init__()
        self.hidden = hidden
        self.embedding = nn.Embedding(VOCAB, dim, padding_idx=PAD)
        self.forward_gru = nn.GRU(dim, enc, batch_first=True)
        self.backward_gru = nn.GRU(dim, enc, batch_first=True)
        self.bridge = nn.Linear(2*enc, hidden)
        self.cell = nn.GRUCell(2*dim, hidden)
        self.key = nn.Linear(2*enc, dim, bias=False)
        self.query = nn.Linear(hidden, dim, bias=False)
        self.energy = nn.Linear(dim, 1, bias=False)
        self.combine = nn.Linear(hidden + 2*enc, dim)
        self.output = nn.Linear(dim, VOCAB, bias=False)
        self.output.weight = self.embedding.weight
        self.drop = nn.Dropout(drop)
        nn.init.normal_(self.embedding.weight, std=dim**-.5)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()

    def encode(self, src):
        # Reverse valid prefixes only. No padding flows into either direction.
        last = src.ne(PAD).sum(1)-1
        rows = torch.arange(len(src), device=src.device)
        col = torch.arange(src.size(1), device=src.device)
        rev = torch.where(col <= last[:,None], last[:,None]-col, col)
        x = self.drop(self.embedding(src))
        fw, _ = self.forward_gru(x)
        bw, _ = self.backward_gru(x[rows[:,None], rev])
        initial = self.bridge(torch.cat([fw[rows,last], bw[rows,last]],-1)).tanh()
        memory = torch.cat([fw, bw[rows[:,None],rev]],-1)
        state = torch.cat([initial, x.new_zeros(len(src),x.size(-1))],-1)
        return memory, state[None]

    def decode(self, tokens, hidden, memory, pad, capture=False, feed=True):
        keys = self.key(memory)
        h, prev = hidden[0].split([self.hidden, self.embedding.embedding_dim],-1)
        outputs, weights = [], []
        for x in self.drop(self.embedding(tokens)).unbind(1):
            h = self.cell(torch.cat((x,prev if feed else torch.zeros_like(prev)),1),h)
            e = self.energy(torch.tanh(keys + self.query(h)[:,None])).squeeze(-1)
            w = e.masked_fill(pad, float('-inf')).float().softmax(-1)
            ctx = torch.bmm(w[:,None],memory)[:,0]
            prev = self.combine(torch.cat([h,ctx],-1)).tanh()
            outputs.append(prev)
            if capture:
                weights.append(w)
        logits = self.output(self.drop(torch.stack(outputs,1)))
        return logits, torch.cat([h,prev],-1)[None], torch.stack(weights,1) if capture else None

    def forward(self, src, prefix, feed=True):
        memory, hidden = self.encode(src)
        return self.decode(prefix,hidden,memory,src.eq(PAD),feed=feed)[0]
