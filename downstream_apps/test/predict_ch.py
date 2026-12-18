#!/usr/bin/env python3
"""
Evaluate a fine-tuned Surya checkpoint on one set of the CHeSS targets.

Run it from the repository root, with the options of the training (``train_ch.py``):

    CUDA_VISIBLE_DEVICES=0 python -m downstream_apps.test.predict_ch \
        runs_chess/stride_c0.8_union_s42/best-val_iou.ckpt \
        --targets-dir ~/data/CHESS/Surya_targets/stride_c0.8 --target union --split test

It writes to ``--output-dir`` (default ``<split>_<target>`` next to the checkpoint):

- ``metrics_native.csv``: for each image, the IoU and the Dice coefficient of the prediction
  thresholded at 0.5 against the mask, both on the 4096 x 4096 grid of the Surya stack
  (the ``val_metrics`` of the training), and the areas in pixels;
- ``predictions.npz``: the names of the images and their predicted probabilities on the
  grid of the U-Net of CHeSS (``--size``, 512 by default), to be scored there by
  ``python -m UNet.score`` with the same targets and the same code as the U-Net runs;
- ``memory.json``, ``time.json``.

**Grid of the U-Net.** The U-Net reads the central 4096 x 4096 pixels (0.5 arcsec) of the
HelioCloud level 2 image and averages them over blocks of 8 x 8 pixels. The predicted
probability is put on that grid in the same two steps: each 0.5 arcsec pixel takes the
probability of the nearest pixel of the Surya grid (``scale``, ``x0``, ``y0`` of ``index.csv``,
fitted by ``make_surya_dataset.py``), then the blocks are averaged.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from downstream_apps.test import chess_common as common
from downstream_apps.test.datasets.ch_dataset import CHDSDataset
from downstream_apps.test.lightning_modules.pl_simple_baseline import CHLightningModule
from workshop_infrastructure.assets import ensure_assets
from workshop_infrastructure.datasets.builders import build_helio_datasets
from workshop_infrastructure.utils import build_scalers

# Cropped HelioCloud level 2 image read by the U-Net of CHeSS: 4096 pixels of 0.5 arcsec,
# disk centre at the 0-based pixel 2047.5.
CROP_SIZE, CROP_SCALE, CROP_CENTRE = 4096, 0.5, 2047.5


def to_unet_grid(probability: np.ndarray, scale: float, x0: float, y0: float, size: int) -> np.ndarray:
    """Put a probability map of the Surya grid on the grid of the U-Net (see the module docstring)."""
    nearest, inside = [], []
    for centre, length in zip((y0, x0), probability.shape):
        pixels = np.rint((np.arange(CROP_SIZE) - CROP_CENTRE) * CROP_SCALE / scale + centre).astype(int)
        inside.append((pixels >= 0) & (pixels < length))
        nearest.append(pixels.clip(0, length - 1))
    fine = probability[np.ix_(*nearest)] * np.outer(*inside)
    factor = CROP_SIZE // size
    return fine.reshape(size, factor, size, factor).mean(axis=(1, 3))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("checkpoint", type=Path, help="Checkpoint written by train_ch.py.")
    common.add_data_arguments(parser)
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--size", type=int, default=512, help="Side of the images of the U-Net, a divisor of 4096.")
    parser.add_argument("--precision", default="bf16-mixed", help="As in the training: bf16-mixed, 16-mixed or 32-true.")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_float32_matmul_precision("medium")
    cfg = common.load_chess_config(args, valid_split=args.split)
    cfg.batch_size = 1  # one image at a time: the metrics are those of each image
    output_dir = args.output_dir or args.checkpoint.parent / f"{args.split}_{args.target}"
    output_dir.mkdir(parents=True, exist_ok=True)

    ensure_assets(cfg, which=["scalers"])
    scalers = build_scalers(info=cfg.data.scalers_path)
    _, dataset = build_helio_datasets(cfg, CHDSDataset, scalers=scalers, **common.dataset_arguments(cfg))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
                        multiprocessing_context="spawn" if args.num_workers else None)

    # Name and fitted grid of every sample, found by the timestep of its stack.
    index = pd.read_csv(args.targets_dir.expanduser() / "index.csv", parse_dates=["timestep"]).set_index("timestep")

    # The model is rebuilt as it was trained (LoRA included) before its weights are restored.
    model = common.adapt_model(cfg, common.build_model(cfg))
    lit_model = CHLightningModule.load_from_checkpoint(
        str(args.checkpoint), model=model, metrics=common.build_metrics(), lr=cfg.learning_rate,
        batch_size=1, map_location="cpu", strict=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lit_model.eval().to(device)
    metric = common.build_metrics()["val_metrics"]
    autocast_dtype = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16}.get(args.precision)
    autocast = device == "cuda" and autocast_dtype is not None

    names, probabilities, rows = [], [], []
    start = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = {key: (value.to(device) if torch.is_tensor(value) else value) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast):
                logits = lit_model(batch).float()
            target = batch["mask"].float()
            scores, _ = metric(logits, target)
            probability = torch.sigmoid(logits)[0].cpu().numpy()
            predicted, mask = probability > 0.5, target[0].cpu().numpy() > 0.5
            sample = index.loc[pd.Timestamp(batch["ds_index"][0])]
            names.append(sample["name"])
            probabilities.append(to_unet_grid(probability, sample.scale, sample.x0, sample.y0, args.size))
            rows.append({
                "date": sample["name"],
                "iou": float(scores["iou"]),
                "dice_coef": float(scores["dice_coef"]),
                "intersection_px": int((mask & predicted).sum()),
                "target_px": int(mask.sum()),
                "predicted_px": int(predicted.sum()),
            })
            print(f"{rows[-1]['date']}  IoU {rows[-1]['iou']:.3f}  Dice {rows[-1]['dice_coef']:.3f}", flush=True)
    duration = time.time() - start

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "metrics_native.csv", index=False, float_format="%.4f")
    np.savez_compressed(output_dir / "predictions.npz", names=names,
                        probabilities=np.stack(probabilities).astype(np.float16))
    (output_dir / "time.json").write_text(json.dumps(
        {"images": len(metrics), "prediction_s": round(duration), "s_per_image": round(duration / max(len(metrics), 1), 2)}, indent=2))
    print(f"{len(metrics)} images on the Surya grid: mean IoU {metrics.iou.mean():.3f}, mean Dice {metrics.dice_coef.mean():.3f}")
    print("[MEMORY]", common.save_peak_memory(output_dir / "memory.json"))
    print(f"metrics_native.csv and predictions.npz: {output_dir}")


if __name__ == "__main__":
    main()
