"""One-device balanced smoke test, with local training state archived to CoreWeave."""
import argparse
import logging
from functools import partial
from dataclasses import replace
from pathlib import Path

import jax
from levanter.main import train_lm
from levanter.tracker.json_logger import JsonLoggerConfig

from .archive import publish
from .experiment import TOKENIZER, training


def smoke_config(data: Path, output: Path, restore: bool = False, resume: bool = False) -> train_lm.TrainLmConfig:
    base = training("balanced", True, "unused").config.train_config
    components = {
        name: replace(item, source=replace(item.source, train_urls=[], validation_urls=[],
                                           cache_dir=str(data / name)), cache_dir=str(data / name))
        for name, item in base.data.components.items()
    }
    ckpt = output / "native"
    load_path = ckpt / "step-19" if restore else ckpt / "step-9"
    trainer = replace(base.trainer, id="dna-exp602-balanced-h100-smoke", per_device_parallelism=32,
                      distributed=replace(base.trainer.distributed, initialize_jax_distributed=False),
                      tracker=JsonLoggerConfig(), load_checkpoint=restore or resume,
                      load_checkpoint_path=str(load_path) if restore or resume else None,
                      checkpointer=replace(base.trainer.checkpointer, base_path=str(output / "restore-check" if restore else ckpt),
                                           append_run_id_to_base_path=False))
    return replace(base, data=replace(base.data, tokenizer=TOKENIZER, components=components, auto_build_caches=False),
                   trainer=trainer, hf_save_path=None if restore else str(output / "hf"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    devices = jax.devices()
    if len(devices) != 1 or "H100" not in devices[0].device_kind:
        raise RuntimeError(f"Expected exactly one H100, got {devices}")
    config = smoke_config(args.data.resolve(), args.output.resolve(), args.restore, args.resume)
    callback = None if args.restore else partial(publish, args.output.resolve())
    train_lm.main(config, checkpoint_callback=callback)
