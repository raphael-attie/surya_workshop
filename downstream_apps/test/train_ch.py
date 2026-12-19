#!/usr/bin/env python3
"""
Fine-tune Surya to segment coronal holes on the targets of the CHeSS project.

The same model, loss, metrics and Lightning module as ``2_finetune_template_1D.ipynb``,
as a script, on the sets written by ``make_surya_dataset.py`` of the CHeSS repository
(see ``chess_common.py``). Run it from the repository root, on one GPU:

    CUDA_VISIBLE_DEVICES=0 python -m downstream_apps.test.train_ch \
        --targets-dir ~/data/CHESS/Surya_targets/stride_c0.8 --target union --max-epochs 20

It writes to ``--run-dir`` (default ``runs_chess/<set of targets>_<target>_s<seed>``):

- ``best-val_loss.ckpt``: the epoch with the lowest validation loss, as in the notebook;
- ``best-val_iou.ckpt``: the epoch with the highest validation IoU, the criterion of the
  U-Net runs of CHeSS that this one is compared with;
- ``last.ckpt``: the last epoch. A run started again in the same directory resumes from it;
- ``metrics.csv``: the losses and metrics of every step and epoch;
- ``wandb/``: the same, with the use of the GPU and of the memory over time, for Weights and
  Biases, as in the notebook. A machine that is logged in (``wandb login``) uploads it during
  the run; another one records it offline, to upload later with ``wandb sync <run>/wandb/offline-run-*``;
- ``config.json`` (options and number of images), ``memory.json`` (peak memory),
  ``time.json`` (duration of the training).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch is imported

from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from downstream_apps.test import chess_common as common
from downstream_apps.test.datasets.ch_dataset import CHDSDataset
from workshop_infrastructure.assets import ensure_assets
from workshop_infrastructure.datasets.builders import build_helio_dataloaders
from workshop_infrastructure.utils import build_scalers, load_pretrained_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    common.add_data_arguments(parser)
    parser.add_argument("--max-epochs", type=int, default=None, help="Override training.max_epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Override training.seed.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap the number of training and of validation samples (quick tests).")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Override training.learning_rate. With --schedule onecycle, the highest rate.")
    parser.add_argument("--schedule", choices=("constant", "onecycle"), default="constant",
                        help="constant, as in the notebook, or onecycle: a short warm-up to the "
                             "learning rate, then a cosine decay to nearly zero at the last epoch.")
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--accumulate-grad-batches", type=int, default=1,
                        help="Batches whose gradients are summed before each optimizer step.")
    parser.add_argument("--precision", default="bf16-mixed", help="Lightning precision (the notebook: bf16-mixed).")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--no-wandb", action="store_true", help="Do not log to Weights and Biases.")
    return parser.parse_args()


def build_wandb_logger(cfg, run_dir: Path, options: dict):
    """The Weights and Biases logger of the notebook, or None when it cannot be made.

    Offline when this machine is not logged in: nothing is asked and the run is kept on disk.
    """
    try:
        import wandb
        from lightning.pytorch.loggers import WandbLogger

        offline = os.environ.get("WANDB_MODE") == "offline" or not wandb.api.api_key
        logger = WandbLogger(entity=cfg.wandb_entity, project=cfg.wandb_project, name=run_dir.name,
                             log_model=False, save_dir=str(run_dir),
                             # not offline=True, which sets a mode that this wandb takes for online
                             mode="offline" if offline else "online",
                             config={**options, "host": platform.node()})
        logger.experiment  # starts the run now: a failure is caught here, not during the training
        print(f"[WANDB] project {cfg.wandb_project}, run {run_dir.name}, {'offline' if offline else 'online'}")
        return logger
    except Exception as error:  # the training must not depend on it
        print(f"[WANDB] not used: {error!r}")
        return None


class EpochReport(L.Callback):
    """Print one line per epoch: its duration and the validation loss and metrics."""

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self.start = time.time()

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        shown = ("train_loss", "val_loss", "val_metric_iou", "val_metric_dice_coef")
        values = "  ".join(f"{name} {float(trainer.callback_metrics[name]):.4f}" for name in shown if name in trainer.callback_metrics)
        print(f"[EPOCH {trainer.current_epoch + 1}] {time.time() - self.start:.0f} s  {values}", flush=True)


def main() -> None:
    args = parse_args()
    torch.set_float32_matmul_precision("medium")

    cfg = common.load_chess_config(args)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    max_epochs = args.max_epochs if args.max_epochs is not None else cfg.max_epochs
    run_dir = args.run_dir or Path("runs_chess") / f"{args.targets_dir.name}_{args.target}_s{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(cfg.seed, workers=True)

    ensure_assets(cfg, which=["scalers", "weights"])
    scalers = build_scalers(info=cfg.data.scalers_path)
    train_loader, val_loader = build_helio_dataloaders(
        cfg,
        CHDSDataset,
        scalers=scalers,
        num_workers=args.num_workers,
        val_num_workers=min(args.num_workers, 2),
        prefetch_factor=1,  # a batch of full-resolution stacks is large: keep one in flight per worker
        seed=cfg.seed,
        **common.dataset_arguments(cfg, args.max_samples),
    )
    n_train, n_val = len(train_loader.dataset), len(val_loader.dataset)
    print(f"[DATA] train: {n_train} samples | validation: {n_val} samples | batch size: {cfg.batch_size}")

    model = common.build_model(cfg)
    load_pretrained_weights(model, cfg.model.pretrained_path)
    model = common.adapt_model(cfg, model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    lit_model = common.build_lightning_module(cfg, model, schedule=args.schedule,
                                              bce_weight=args.bce_weight, dice_weight=args.dice_weight)

    options = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    options.update(max_epochs=max_epochs, seed=cfg.seed, batch_size=cfg.batch_size, learning_rate=cfg.learning_rate,
                   lora_rank=cfg.model.lora_config.r, lora_alpha=cfg.model.lora_config.lora_alpha,
                   train_samples=n_train, validation_samples=n_val,
                   trainable_parameters=trainable, parameters=total)
    (run_dir / "config.json").write_text(json.dumps(options, indent=2))

    checkpoints = [
        ModelCheckpoint(dirpath=run_dir, filename="best-val_loss", monitor="val_loss", mode="min",
                        save_top_k=1, enable_version_counter=False),
        ModelCheckpoint(dirpath=run_dir, filename="best-val_iou", monitor="val_metric_iou", mode="max",
                        save_top_k=1, enable_version_counter=False),
        # Rewritten at every epoch: a run that was interrupted starts again from it.
        ModelCheckpoint(dirpath=run_dir, filename="last", save_top_k=1, enable_version_counter=False),
    ]
    last = run_dir / "last.ckpt"
    loggers = [CSVLogger(str(run_dir), name=None, version="")]
    if not args.no_wandb and (wandb_logger := build_wandb_logger(cfg, run_dir, options)) is not None:
        loggers.append(wandb_logger)
    trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=args.precision if torch.cuda.is_available() else "32-true",
        deterministic=cfg.deterministic,
        benchmark=False,
        logger=loggers,
        callbacks=[*checkpoints, EpochReport()],
        accumulate_grad_batches=args.accumulate_grad_batches,
        log_every_n_steps=1,
        enable_progress_bar=False,
    )
    start = time.time()
    if last.exists():
        print(f"[CKPT] resuming from {last}")
    trainer.fit(lit_model, train_loader, val_loader, ckpt_path=str(last) if last.exists() else None)
    duration = time.time() - start

    scores = {}
    for checkpoint in checkpoints[:2]:
        if checkpoint.best_model_score is not None:
            scores[checkpoint.monitor] = float(checkpoint.best_model_score)
            print(f"[CKPT] best {checkpoint.monitor}: {scores[checkpoint.monitor]:.4f} ({checkpoint.best_model_path})")
    (run_dir / "time.json").write_text(json.dumps(
        {"training_s": round(duration), "epochs": trainer.current_epoch, "s_per_epoch": round(duration / max(trainer.current_epoch, 1)),
         "best": scores}, indent=2))
    print("[MEMORY]", common.save_peak_memory(run_dir / "memory.json"))


if __name__ == "__main__":
    main()
