"""Training loop: bf16 autocast, AdamW + warmup/cosine, length-bucketed batches,
periodic dev evaluation on whole documents, resumable checkpoints, tqdm ETA.

Batches are built from *character* lengths for every representation, so all runs
see the same segments in the same batches and get the same number of updates
per epoch; only the units inside a segment differ.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..features import PAD_ID, load_representation
from ..features.data import (
    ArrowStrings,
    Seq2SeqDataset,
    TokenBudgetSampler,
    collate,
    load_arrow_pairs,
)
from ..models import build_model, count_parameters
from ..pipeline import load_gap_map
from .checkpoint import load_checkpoint, save_checkpoint
from .loss import sequence_loss
from .translator import Translator, autocast_context, evaluate_documents


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def limit_gpu_memory(device: torch.device, fraction: float = 0.9) -> None:
    """Cap PyTorch's GPU memory so that it never spills into system RAM.

    When a GPU is full, PyTorch frees its cached blocks and tries again.  On Windows
    the driver hands out (very slow) system RAM instead of reporting a full GPU, so
    the cache grows without limit; the cap brings the normal behaviour back.
    """
    if device.type == "cuda":
        # this call rejects a plain "cuda" device: it needs the GPU's number
        index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.set_per_process_memory_fraction(fraction, index)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_lambda(warmup: int, total: int, min_ratio: float):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


def make_optimizer(model: torch.nn.Module, cfg: dict, device: torch.device):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "embed" in name:  # biases, LayerNorms, embeddings
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.get("weight_decay", 0.01)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=cfg["lr"],
        betas=tuple(cfg.get("betas", (0.9, 0.98))),
        eps=1e-8,
        fused=device.type == "cuda",
    )


def dev_documents(path: str | Path, limit: int | None, seed: int):
    frame = pl.read_parquet(path, columns=["ID", "Franco_clean", "Egyptian_clean"])
    if limit is not None and limit < frame.height:
        frame = frame.sample(limit, seed=seed, shuffle=False)
    return (
        frame["ID"].to_list(),
        frame["Franco_clean"].to_list(),
        frame["Egyptian_clean"].to_list(),
    )


class Trainer:
    def __init__(self, config: dict, *, fresh: bool = False) -> None:
        self.config = config
        self.name = config["name"]
        tcfg, dcfg, ocfg = config["train"], config["data"], config["output"]
        self.tcfg = tcfg
        seed_everything(tcfg.get("seed", 454))
        self.device = pick_device(tcfg.get("device", "auto"))
        limit_gpu_memory(self.device, tcfg.get("gpu_memory_fraction", 0.9))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.amp = tcfg.get("amp", "bf16") if self.device.type == "cuda" else None
        self.ckpt_dir = Path(ocfg["checkpoints"]) / self.name
        self.run_dir = Path(ocfg["runs"]) / self.name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.source, self.target = load_representation(
            config["representation"], dcfg["features"]
        )
        self.model = build_model(config["model"], self.source, self.target).to(
            self.device
        )
        logger.info(
            "{}: {} model, representation {}, {:,} parameters, device {}",
            self.name,
            config["model"]["type"],
            config["representation"],
            count_parameters(self.model),
            self.device,
        )
        self.gap_map = (
            load_gap_map(dcfg["gap_map"]) if Path(dcfg["gap_map"]).exists() else None
        )

        sources, targets, lengths = load_arrow_pairs(
            dcfg["train"], extra=["src_len", "tgt_len"]
        )
        limit = dcfg.get("train_limit")
        if limit:
            sources = ArrowStrings(sources.array.slice(0, limit))
            targets = ArrowStrings(targets.array.slice(0, limit))
            lengths = lengths.head(limit)
        lens = np.maximum(
            lengths["src_len"].to_numpy(), lengths["tgt_len"].to_numpy()
        ).tolist()
        self.dataset = Seq2SeqDataset(sources, targets, self.source, self.target)
        self.sampler = TokenBudgetSampler(
            lens,
            tcfg["max_chars_per_batch"],
            seed=tcfg.get("seed", 454),
            max_batch_size=tcfg.get("max_batch_size"),
        )
        workers = tcfg.get("num_workers", 4)
        self.loader = DataLoader(
            self.dataset,
            batch_sampler=self.sampler,
            collate_fn=collate,
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=workers > 0,
            prefetch_factor=4 if workers > 0 else None,
        )
        self.steps_per_epoch = len(self.sampler)
        self.total_steps = int(
            tcfg.get("max_steps") or self.steps_per_epoch * tcfg["epochs"]
        )
        logger.info(
            "{:,} segments, {:,} batches per epoch, {:,} steps in total",
            len(self.dataset),
            self.steps_per_epoch,
            self.total_steps,
        )

        self.optimizer = make_optimizer(self.model, tcfg, self.device)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda(
                tcfg.get("warmup_steps", 2000),
                self.total_steps,
                tcfg.get("min_lr_ratio", 0.05),
            ),
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp == "fp16")
        self.translator = Translator(
            self.model,
            self.source,
            self.target,
            self.device,
            amp=self.amp,
            batch_chars=tcfg.get("eval_batch_chars", 40_000),
        )
        _, self.dev_src, self.dev_ref = dev_documents(
            dcfg["dev"], tcfg.get("eval_docs", 1000), tcfg.get("seed", 454)
        )
        self.step, self.epoch, self.batch_in_epoch = 0, 0, 0
        self.best_cer = float("inf")
        self.history: list[dict] = []
        if not fresh and (self.ckpt_dir / "last.pt").exists():
            self._resume(self.ckpt_dir / "last.pt")

    # ------------------------------------------------------------ checkpoints
    def _payload(self, full: bool) -> dict:
        payload = {
            "config": self.config,
            "model": self.model.state_dict(),
            "gap_map": self.gap_map,
            "step": self.step,
            "best_cer": self.best_cer,
        }
        if full:
            payload |= {
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "epoch": self.epoch,
                "batch_in_epoch": self.batch_in_epoch,
                "history": self.history,
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                },
            }
        return payload

    def save(self, best: bool = False) -> None:
        save_checkpoint(self.ckpt_dir / "last.pt", self._payload(full=True))
        if best:
            save_checkpoint(self.ckpt_dir / "best.pt", self._payload(full=False))

    def _resume(self, path: Path) -> None:
        ckpt = load_checkpoint(path, self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.step, self.epoch = ckpt["step"], ckpt["epoch"]
        self.batch_in_epoch = ckpt["batch_in_epoch"]
        self.best_cer, self.history = ckpt["best_cer"], ckpt.get("history", [])
        random.setstate(ckpt["rng"]["python"])
        np.random.set_state(ckpt["rng"]["numpy"])
        torch.set_rng_state(ckpt["rng"]["torch"].cpu())
        logger.info(
            "resumed {} at step {:,} (epoch {}, batch {:,})",
            self.name,
            self.step,
            self.epoch,
            self.batch_in_epoch,
        )

    # ------------------------------------------------------------- evaluation
    def evaluate_dev(self) -> dict:
        metrics, _ = evaluate_documents(
            self.translator,
            self.dev_src,
            self.dev_ref,
            self.gap_map,
            progress=True,
            desc=f"dev eval @ {self.step:,}",
        )
        return metrics

    def _log(self, record: dict) -> None:
        self.history.append(record)
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------------ train
    def train(self) -> dict:
        tcfg = self.tcfg
        label_smoothing = tcfg.get("label_smoothing", 0.1)
        clip = tcfg.get("clip_norm", 1.0)
        log_every, eval_every = tcfg.get("log_every", 50), tcfg.get("eval_every", 4000)
        save_every = tcfg.get("save_every", 1000)
        writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(str(self.run_dir / "tb"))
        except ImportError:  # tensorboard is optional
            logger.warning("tensorboard not available; logging to metrics.jsonl only")

        bar = tqdm(
            total=self.total_steps,
            initial=self.step,
            desc=self.name,
            unit="step",
            dynamic_ncols=True,
            smoothing=0.05,
        )
        self.model.train()
        zero = torch.zeros((), device=self.device)
        window_loss, window_tokens, window_start = (
            zero.clone(),
            zero.clone(),
            time.time(),
        )
        try:
            while self.step < self.total_steps:
                self.sampler.set_epoch(self.epoch, self.batch_in_epoch)
                for batch in self.loader:
                    batch = {
                        k: v.to(self.device, non_blocking=True)
                        for k, v in batch.items()
                    }
                    target = batch["tgt"][:, 1:]
                    with autocast_context(self.device, self.amp):
                        loss = sequence_loss(
                            self.model, batch, label_smoothing=label_smoothing
                        )
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), clip
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.step += 1
                    self.batch_in_epoch += 1
                    bar.update(1)

                    tokens = (target != PAD_ID).sum()
                    window_loss += loss.detach() * tokens  # stays on the GPU: no sync
                    window_tokens += tokens
                    if self.step % log_every == 0:
                        elapsed = time.time() - window_start
                        n_tokens = float(window_tokens)
                        avg = float(window_loss) / max(1.0, n_tokens)
                        lr = self.scheduler.get_last_lr()[0]
                        bar.set_postfix(
                            loss=f"{avg:.3f}",
                            lr=f"{lr:.2e}",
                            tok_s=f"{n_tokens / max(elapsed, 1e-9):,.0f}",
                            best_cer=f"{self.best_cer:.4f}"
                            if self.best_cer < 1e9
                            else "-",
                        )
                        if writer:
                            writer.add_scalar("train/loss", avg, self.step)
                            writer.add_scalar("train/lr", lr, self.step)
                            writer.add_scalar(
                                "train/grad_norm", float(grad_norm), self.step
                            )
                        window_loss, window_tokens = zero.clone(), zero.clone()
                        window_start = time.time()
                    last = self.step >= self.total_steps
                    if self.step % eval_every == 0 or last:
                        metrics = self.evaluate_dev()
                        improved = metrics["cer"] < self.best_cer
                        self.best_cer = min(self.best_cer, metrics["cer"])
                        self._log({"step": self.step, "epoch": self.epoch, **metrics})
                        if writer:
                            for key in ("cer", "wer", "exact_match"):
                                writer.add_scalar(f"dev/{key}", metrics[key], self.step)
                        tqdm.write(
                            f"[{self.name}] step {self.step:,}: dev CER {metrics['cer']:.4f} "
                            f"WER {metrics['wer']:.4f} exact {metrics['exact_match']:.3f}"
                            + ("  (best)" if improved else "")
                        )
                        self.save(best=improved)
                    elif self.step % save_every == 0:
                        self.save()
                    if last:
                        break
                else:  # epoch finished
                    self.epoch += 1
                    self.batch_in_epoch = 0
                    continue
                break
        except KeyboardInterrupt:
            tqdm.write(
                f"[{self.name}] interrupted at step {self.step:,}; saving last.pt to resume"
            )
            self.save()
            raise
        finally:
            bar.close()
            if writer:
                writer.close()
        self.save()
        return {"step": self.step, "best_dev_subset_cer": self.best_cer}
