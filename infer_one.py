"""Run the study's three-seed Stage 2B ensemble for one existing manifest row."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch

sys.path.insert(0, str(Path.cwd()))
from retimamba.augmentations import tta_views
from retimamba.config import load_config
from retimamba.models import load_weights
from scripts.train_cv import build_architecture, forward_model, make_loader, move_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--training", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.manifest, dtype={"image_id": str, "record_id": str})
    row = frame.loc[frame.record_id.eq(args.record_id)].copy()
    if len(row) != 1:
        parser.error("record ID must identify exactly one manifest row")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the study GroupMamba backbone")
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    seeds = (42, 2026, 3407)
    config = load_config(str(args.training / "seed_42/config.json"))
    loader = make_loader(row, config, "stage2b", "none", training=False,
                         batch_size=1, workers=0, shuffle=False)
    clahe, = [op for op in loader.dataset.transform.transforms
              if op.__class__.__name__ == "CLAHE"]
    clahe.clip_limit = (3.0, 3.0)
    batch = move_batch(next(iter(loader)), device)
    probabilities = {}
    with torch.inference_mode():
        views = tta_views(batch["image"], config["evaluation"]["tta_views"])
        for seed in seeds:
            folder = args.training / f"seed_{seed}"
            settings = load_config(str(folder / "config.json"))
            if (settings["model"] != config["model"] or
                settings["evaluation"]["tta_views"] != config["evaluation"]["tta_views"]):
                raise ValueError(f"Inconsistent model or evaluation settings for seed {seed}")
            model = build_architecture(settings, "stage2b")
            load_weights(model, str(folder / "stage2b/fold_1/best.pth"), strict=True)
            model = model.to(device).eval()
            logits = [forward_model(model, {**batch, "image": image}, "stage2b").float()
                      for image in views]
            probabilities[str(seed)] = torch.stack(logits).mean(0).sigmoid().item()
            del model
    print(json.dumps({"per_seed_g2plus_score": probabilities,
                      "ensemble_g2plus_score": sum(probabilities.values()) / len(seeds)}))


if __name__ == "__main__":
    main()
