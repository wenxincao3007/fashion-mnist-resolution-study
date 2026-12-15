import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import train
import torch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader


MODELS = ("MLP", "CNN", "CNN + augmentation", "CNN-A14", "CNN-A7")
RESOLUTIONS = (28, 21, 14, 10, 7, 5)
SPLIT_SEED = 42
RUN_SEEDS = (42, 43, 44)
LOGGER = logging.getLogger(__name__)


def resize_roundtrip(images, resolution):
    if resolution == 28:
        return images
    reduced = interpolate(images, size=(resolution, resolution), mode="bilinear",
                          align_corners=False, antialias=True)
    return interpolate(reduced, size=(28, 28), mode="bilinear", align_corners=False)


def make_augmentation(seed, name):
    generator = torch.Generator().manual_seed(seed)

    def augment(images):
        draw = torch.rand(images.size(0), generator=generator)
        output = images.clone()
        if name in MODELS[3:]:
            mask = draw >= 0.5
            if mask.any():
                output[mask] = resize_roundtrip(images[mask], 14 if name == MODELS[3] else 7)
            return output
        for resolution, mask in ((14, (draw >= 0.5) & (draw < 0.75)), (7, draw >= 0.75)):
            if mask.any():
                output[mask] = resize_roundtrip(images[mask], resolution)
        return output

    return augment


def make_model(name, seed):
    torch.manual_seed(seed)
    return train.make_models()["MLP" if name == "MLP" else "CNN"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--reuse", type=Path, help="Original 9-run directory")
    args = p.parse_args()
    out = args.output
    for key in ("logs","metrics","figures","cases","checkpoints"):
        (out/key).mkdir(parents=True,exist_ok=True)
    manifest = out/"metrics/training.json"
    if manifest.exists():
        p.error("Use a fresh output directory")
    logging.basicConfig(level=logging.INFO,format="%(message)s",handlers=[logging.FileHandler(out/"logs/training.log",mode="w")])
    torch.set_num_threads(4)
    training, val = train.split_development(train.OfficialFashionMNIST(train.ROOT/"data",train=True),SPLIT_SEED)
    batches = DataLoader(val,batch_size=128)
    runs = []
    if args.reuse:
        import shutil
        old = json.loads((args.reuse/"metrics/metrics.json").read_text())
        shutil.copyfile(args.reuse/"logs/training.log",out/"logs/original.log")
        for run in old["runs"]:
            model = make_model(run["model"],run["seed"])
            f = run["checkpoint"]
            shutil.copyfile(args.reuse/"checkpoints"/f,out/"checkpoints"/f)
            model.load_state_dict(torch.load(out/"checkpoints"/f,weights_only=True))
            loss, acc, *_ = train.evaluate(model,batches,torch.nn.CrossEntropyLoss())
            t = run["training"]
            assert acc == t["best_val_accuracy"] and abs(loss-t["history"][t["best_epoch"]-1]["val_loss"]) < 1e-5
            run.pop("tests")
            runs.append(run)
        LOGGER.info("Verified nine original checkpoints on 6000 validation samples")
    for seed in RUN_SEEDS:
        opt = SimpleNamespace(seed=seed,epochs=10,batch_size=128,learning_rate=0.001)
        for i,name in enumerate(MODELS):
            if args.reuse and i < 3:
                continue
            model = make_model(name,seed)
            aug = make_augmentation(seed,name) if i>=2 else None
            info,weights = train.train_to_best(f"seed={seed} {name}",model,training,batches,opt,aug)
            f = f"seed-{seed}-{('mlp','cnn','cnn-aug','a14','a7')[i]}.pt"
            torch.save(weights,out/"checkpoints"/f)
            runs.append(dict(seed=seed,model=name,checkpoint=f,training=info))
            manifest.write_text(json.dumps(runs,indent=2))

if __name__ == "__main__":
    main()
