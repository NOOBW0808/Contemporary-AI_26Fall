"""Training-only vocabulary, original split loading, and shared corpus metrics."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset

SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]


def tokens(text):
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text.lower(), re.UNICODE)


class Vocab:
    def __init__(self, sentences=None, words=None):
        if words is None:
            counts = Counter(t for text in sentences for t in tokens(text))
            words = SPECIAL + [w for w, n in counts.most_common() if n >= 2]
        self.words = words
        self.ids = {w: i for i, w in enumerate(words)}

    def __len__(self):
        return len(self.words)

    def encode(self, text):
        return torch.tensor([2] + [self.ids.get(t, 1) for t in tokens(text)] + [3])

    def decode(self, ids):
        out = []
        for i in ids:
            if i == 3:
                break
            if i not in (0, 2):
                out.append(self.words[i])
        return re.sub(r"\s+([,.!?;:])", r"\1", " ".join(out))


class Pairs(Dataset):
    def __init__(self, split, source, target):
        self.rows = [(source.encode(row["de"]), target.encode(row["en"]),
                      row["en"], row["de"]) for row in split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(rows):
    x, y, refs, sources = zip(*rows)
    return (pad_sequence(x, batch_first=True), pad_sequence(y, batch_first=True),
            refs, sources)


def load_data(path):
    raw = load_from_disk(str(path))
    sizes = {s: len(raw[s]) for s in ("train", "validation", "test")}
    if sizes != {"train": 29000, "validation": 1014, "test": 1000}:
        raise ValueError(f"Original Multi30k splits required, received {sizes}")
    source = Vocab(raw["train"]["de"])
    target = Vocab(raw["train"]["en"])
    sets = {s: Pairs(raw[s], source, target) for s in sizes}
    hashes = {str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in Path(path).rglob("*.arrow")}
    meta = {"direction": "de->en", "split_sizes": sizes, "arrow_sha256": hashes,
            "vocab_sizes": {"de": len(source), "en": len(target)},
            "preprocessing": "lowercase; Unicode regex; min_freq=2; train vocabulary only"}
    return source, target, sets, meta


def loaders(sets, batch_size, seed, smoke=False):
    result = {}
    for split, dataset in sets.items():
        if smoke:
            dataset = Subset(dataset, range(64 if split == "train" else 16))
        result[split] = DataLoader(dataset, batch_size=batch_size,
                                   shuffle=split == "train", collate_fn=collate,
                                   generator=torch.Generator().manual_seed(seed))
    return result


def metrics(predictions, references):
    """Corpus BLEU (NLTK method3 smoothing), macro ROUGE-L F1; all scaled 0..100."""
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    pred = [tokens(x) for x in predictions]
    refs = [tokens(x) for x in references]
    result = {f"BLEU-{n}": 100 * corpus_bleu([[r] for r in refs], pred,
              weights=tuple([1 / n] * n), smoothing_function=SmoothingFunction().method3)
              for n in (1, 2, 4)}
    def rouge(a, b):
        dp = [0] * (len(b) + 1)
        for x in a:
            previous = 0
            for j, y in enumerate(b, 1):
                old = dp[j]
                dp[j] = previous + 1 if x == y else max(dp[j], dp[j - 1])
                previous = old
        return 2 * dp[-1] / max(1, len(a) + len(b))
    result["ROUGE-L"] = 100 * sum(rouge(a, b) for a, b in zip(pred, refs)) / len(refs)
    return result


def bertscore(predictions, references, device):
    """Use assignment's backbone and library defaults, including IDF=False."""
    from bert_score import score
    _, _, f1 = score(predictions, references, model_type="microsoft/deberta-large-mnli",
                      lang="en", device=str(device), verbose=True)
    return float(f1.mean())  # Raw 0..1, unlike BLEU and ROUGE-L.


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")
