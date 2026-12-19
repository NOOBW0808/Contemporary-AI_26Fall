"""CPU-only interruption regression using a synthetic loader in a disposable directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch
import resumable as runner


class Recovery(unittest.TestCase):
    def test_replay(self):
        torch.set_num_threads(1)
        vocab = ["<pad>","<unk>","<bos>","<eos>","one","two"]
        class Words:
            words = vocab
            def __len__(self):
                return len(vocab)
            def decode(self,ids):
                return "one two"
        pairs = [(torch.tensor([2,i,3]),torch.tensor([2,4,i,3]),"one two","eins") for i in [4,5,5,4,5]]
        data = Words(), Words(), {s:pairs for s in ("train","validation","test")}
        cfg = dict(model="rnn",hidden=8,dropout=.2,seed=42,batch_size=2,lr=.001,
                   patience=5,epochs=3,label_smoothing=.1)
        args = SimpleNamespace(device="cpu",smoke=False,max_len=4)
        with TemporaryDirectory() as tmp, patch.object(runner.base,"plots"):
            root = Path(tmp)
            runner.save(root/"manifest.json",dict(code_sha256="fixture"))
            def run(name):
                runner.train_one(cfg,root/name,data,{},args)
                return torch.load(root/name/"last.pt",map_location="cpu",weights_only=True)
            expected = run("full")
            save = runner.save
            def crash(path,obj):
                save(path,obj)
                if path.name=="last.pt" and len(obj["history"])==1:
                    raise InterruptedError
            with patch.object(runner,"save",crash),self.assertRaises(InterruptedError):
                run("partial")
            actual = run("partial")
            for field in ("scheduler","random","bad"):
                self.assertEqual(expected[field],actual[field])
            for field in ("model","optimizer","loaders","cpu","best"):
                torch.testing.assert_close(expected[field],actual[field],rtol=0,atol=0)
            with patch.object(runner.base,"epoch",side_effect=AssertionError("completed run repeated")):
                run("partial")
            cfg["lr"]=.002
            with self.assertRaises(ValueError):
                run("partial")


if __name__=="__main__":
    unittest.main()
