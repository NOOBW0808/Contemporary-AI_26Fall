"""Translate a German sentence from local checkpoints without opening the dataset."""
import argparse
from pathlib import Path

from layout import Results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--model", default="transformer", choices=(
        "rnn","rnn_narrow","rnn_attention","bigru","luong","transformer","joint","ensemble","feeding"))
    parser.add_argument("--seed", type=int, default=42, choices=(42,43,44))
    args = parser.parse_args()
    paths = Results(args.work)
    joint = args.model in ("joint","ensemble")
    feeding = args.model=="feeding"
    folder = paths.root/("feeding" if feeding else "joint")
    required = folder/"joint.model" if joint or feeding else paths.base/"selected_runs.json"
    if not required.is_file():
        parser.error(f"Missing {required}. Translation needs local training checkpoints.")
    import torch
    from evaluate import translate, inputs, joint_model, word_model, Vocab
    from fit import read, digest, spm

    torch.set_num_threads(4)
    device = torch.device(args.device)
    with torch.inference_mode():
        if feeding:
            from score_feeding import predict, weights
            from fit import encode
            out = paths.root/"advanced/feeding"
            frozen = read(out/"selection.json")["winner"]
            proto = (folder/"joint.model").read_bytes()
            net, meta = weights(folder,args.seed,frozen["mode"],device)
            if digest(proto)!=meta["config"]["tokenizer"]["model"] or meta!=read(out/"training"/f"s{args.seed}.json"):
                raise ValueError("Checkpoints or tokenizer differ from validation")
            tok = spm.SentencePieceProcessor(model_proto=proto)
            policy = frozen["policy"]
            print(predict(net,encode(tok,[args.text]),tok,[policy])[policy][0])
        elif joint:
            frozen = read(paths.extension/"selection.json")
            key = "ensemble" if args.model=="ensemble" else f"joint_{args.seed}"
            spec = frozen["systems"][key]
            proto = (folder/"joint.model").read_bytes()
            if digest(proto) != read(folder/"tokenizer.json")["model"]:
                raise ValueError("Tokenizer differs from training")
            tok = spm.SentencePieceProcessor(model_proto=proto)
            members = [joint_model(folder, seed, spec["mode"], device, frozen["validation"])
                       for seed in spec["seeds"]]
            name = "joint_"+spec["mode"]+"_"+"_".join(map(str,spec["seeds"]))
            expected = read(paths.extension/"validation"/name/"scores.json")["spec"]["weights"]
            if expected != [meta["checkpoints"] for _,meta in members]:
                raise ValueError("Checkpoint differs from the selected validation run")
            encoded, decode = inputs({"de":[args.text]}, tok, None, "joint")
            policy = spec["policy"]
            result, _ = translate([net for net,_ in members], encoded, decode, [policy])
            print(result[policy][0])
        else:
            runs = paths.selected()[args.model]
            run = next((p for p in runs if p.name.endswith(f"seed{args.seed}")),None)
            if run is None:
                parser.error(f"No selected {args.model} for seed {args.seed}")
            vocab = read(run/"vocab.json")
            source, target = [Vocab(words=vocab[k]) for k in ("source","target")]
            net, _ = word_model(paths.base,args.model,args.seed,device,(source,target))
            output, _ = net.generate(source.encode(args.text).unsqueeze(0).to(device),max_len=60)
            print(target.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
