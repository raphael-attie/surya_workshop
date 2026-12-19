"""What the training and prediction scripts of the CHeSS comparison share.

The targets come from ``make_surya_dataset.py`` of the CHeSS repository, which pairs each
coronal hole target (STRIDE ``CH_Datasets``, ACWE masks) with its Surya stack and writes,
in one directory: ``surya_<set>.csv`` (index of the stacks of a set), ``labels_<target>.csv``
(catalogue of the masks of one kind of target) and the masks, on the grid of the stacks.
"""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

import torch

from downstream_apps.test.configs import load_ch_config
from downstream_apps.test.lightning_modules.pl_simple_baseline import CHLightningModule
from downstream_apps.test.metrics.template_metrics import CHThresholdMetrics
from workshop_infrastructure.models.finetune_models import HelioSpectformer2D
from workshop_infrastructure.utils import apply_peft_lora

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "config_chess.yaml"
DEFAULT_TARGETS_DIR = Path.home() / "data" / "CHESS" / "Surya_targets" / "stride_c0.8"


def add_data_arguments(parser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--targets-dir", type=Path, default=DEFAULT_TARGETS_DIR,
                        help="Directory written by make_surya_dataset.py of the CHeSS repository.")
    parser.add_argument("--target", default="union",
                        help="Kind of target: the masks listed in labels_<target>.csv of --targets-dir.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers of each loader.")
    parser.add_argument("--lora-rank", type=int, default=None,
                        help="Override model.lora_config.r. Give the same value to predict_ch as to train_ch.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override model.lora_config.lora_alpha.")


def load_chess_config(args, train_split: str = "train", valid_split: str = "validation"):
    """The config of --config, reading the sets and the kind of target named by the arguments."""
    cfg = load_ch_config(str(args.config))
    targets_dir = args.targets_dir.expanduser()
    cfg.data.train_data_path = str(targets_dir / f"surya_{train_split}.csv")
    cfg.data.valid_data_path = str(targets_dir / f"surya_{valid_split}.csv")
    cfg.data.ch_index_path = str(targets_dir / f"labels_{args.target}.csv")
    cfg.data.ch_mask_base_path = str(targets_dir)
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lora_rank is not None:
        cfg.model.lora_config.r = args.lora_rank
    if args.lora_alpha is not None:
        cfg.model.lora_config.lora_alpha = args.lora_alpha
    return cfg


def dataset_arguments(cfg, max_samples=None) -> dict:
    """The arguments of CHDSDataset that are specific to this task."""
    return dict(
        return_surya_stack=True,
        max_number_of_samples=max_samples,
        ds_ch_index_path=cfg.data.ch_index_path,
        ds_ch_mask_base_path=cfg.data.ch_mask_base_path,
        ds_time_column=cfg.data.ds_time_column,
        ds_time_tolerance=cfg.data.ds_time_tolerance,
        ds_match_direction=cfg.data.ds_match_direction,
    )


def build_model(cfg) -> torch.nn.Module:
    """Surya with the segmentation head, frozen or LoRA-adapted as the config says. No weights loaded."""
    model = HelioSpectformer2D.from_config(
        cfg.model,
        dtype=cfg.dtype,
        ft_out_chans=1,
        use_latitude_in_learned_flow=cfg.use_latitude_in_learned_flow,
    )
    return model


def adapt_model(cfg, model) -> torch.nn.Module:
    """Apply the fine-tuning regime of the config (after the pretrained weights are loaded)."""
    if cfg.model.freeze_backbone:
        for name, param in model.named_parameters():
            if name.startswith("backbone."):
                param.requires_grad = False
    if cfg.model.use_lora:
        model = apply_peft_lora(model, cfg.model.lora_config)
    return model


def build_metrics(bce_weight: float = 1.0, dice_weight: float = 1.0) -> dict:
    return {
        mode: CHThresholdMetrics(mode, bce_weight=bce_weight, dice_weight=dice_weight)
        for mode in ("train_loss", "val_loss", "train_metrics", "val_metrics")
    }


class OneCycleCHLightningModule(CHLightningModule):
    """The same module, with the learning rate on one cycle instead of constant.

    The rate rises from lr / 10 to lr over the first tenth of the training, then
    falls to nearly zero along a cosine.
    """

    def configure_optimizers(self):
        optimizer = super().configure_optimizers()
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.1, div_factor=10)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def build_lightning_module(cfg, model, schedule: str = "constant", **metric_arguments) -> CHLightningModule:
    module = OneCycleCHLightningModule if schedule == "onecycle" else CHLightningModule
    return module(model, build_metrics(**metric_arguments), lr=cfg.learning_rate, batch_size=cfg.batch_size)


def save_peak_memory(path: Path) -> dict:
    """Write to path, and return, the most memory this process has used so far, in GB.

    peak_ram_gb is the resident memory of this process (not of its DataLoader workers);
    peak_gpu_gb is what PyTorch allocated on the GPU. Same file as UNet/gpu.py of CHeSS writes.
    """
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    gpu = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    memory = {"peak_ram_gb": round(ram / 2**30, 2), "peak_gpu_gb": gpu and round(gpu / 2**30, 2)}
    Path(path).write_text(json.dumps(memory, indent=2))
    return memory
