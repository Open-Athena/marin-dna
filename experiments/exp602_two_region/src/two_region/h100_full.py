"""One four-H100 training arm with full pinned inputs and durable checkpoints."""
import argparse
from dataclasses import dataclass, fields, replace
from pathlib import Path
import logging
import os
import subprocess
import string

import jax
import numpy as np
from levanter.data import AsyncDataset
from levanter.data.text import LmDataConfig
from levanter.main import train_lm
from levanter.tracker.json_logger import JsonLoggerConfig

from .experiment import ARMS, DATA, TOKENIZER, reference, training


class SequenceRows(AsyncDataset):
    def __init__(self, filename, tokenizer):
        self.rows = np.memmap(filename, dtype=np.uint8, mode="r").reshape(-1, 255)
        letters = string.ascii_letters
        exemplar = reference.TRAIN_FORMAT.build_preprocessor(tokenizer)([{"seq": letters}])[0]
        self.token_ids = np.zeros(256, dtype=np.int32)
        self.weights = np.zeros(256, dtype=np.float32)
        indices = np.frombuffer(letters.encode("ascii"), dtype=np.uint8)
        self.bos = tokenizer.bos_token_id
        if self.bos is None or tokenizer.eos_token_id is not None:
            raise ValueError("Expected the pinned BOS-only tokenizer")
        self.token_ids[indices] = exemplar["input_ids"][1:]
        self.weights[indices] = exemplar["loss_weight"][:-1]

    def is_finite(self):
        return True

    async def async_len(self):
        return len(self.rows)

    async def get_batch(self, indices):
        bases = self.rows[np.asarray(indices, dtype=np.intp)]
        tokens = np.empty((len(indices), 256), dtype=np.int32)
        weights = np.empty_like(tokens, dtype=np.float32)
        tokens[:, 0], tokens[:, 1:] = self.bos, self.token_ids[bases]
        weights[:, :-1], weights[:, -1] = self.weights[bases], 0
        return [{"input_ids": ids, "loss_weight": mask} for ids, mask in zip(tokens, weights, strict=True)]


@dataclass(frozen=True)
class FullData(LmDataConfig):
    input_root: str = ""

    def build_caches(self, split):
        if split != "train":
            return {}
        caches = {}
        for region in self.components:
            ds = SequenceRows(Path(self.input_root) / region / "sequences", self.the_tokenizer)
            if len(ds.rows) != DATA[region][2]:
                raise ValueError(f"Expected {DATA[region][2]} {region} rows, staged {len(ds.rows)}")
            caches[region] = ds
        return caches


def full_config(arm, input_root, output):
    base = training(arm, False, "unused").config.train_config
    components = {
        name: replace(item, source=replace(item.source, train_urls=[], validation_urls=[], cache_dir=None), cache_dir=None)
        for name, item in base.data.components.items()
    }
    kwargs = {field.name: getattr(base.data, field.name) for field in fields(LmDataConfig)}
    kwargs.update(components=components, tokenizer=TOKENIZER, auto_build_caches=False, cache_dir=None)
    trainer = replace(base.trainer, per_device_parallelism=32, tracker=JsonLoggerConfig(),
                      distributed=replace(base.trainer.distributed, initialize_jax_distributed=False),
                      checkpointer=replace(base.trainer.checkpointer, base_path=output + "/native",
                                           append_run_id_to_base_path=False),
                      load_checkpoint=None)
    return replace(base, data=FullData(**kwargs, input_root=str(input_root)), trainer=trainer,
                   hf_save_path=output + "/hf")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("data", type=Path)
    parser.add_argument("output")
    args = parser.parse_args()
    devices = jax.devices()
    if len(devices) != 4 or any("H100" not in dev.device_kind for dev in devices):
        raise RuntimeError(f"Expected four local H100s, found {devices}")
    print(f"Training {args.arm} on {devices}", flush=True)
    def archive(step):
        subprocess.run([os.environ["EXP602_UV"], "run", "--no-project", "--isolated", "--with", "boto3==1.44.1",
                        "--python", "3.12", "python", os.environ["EXP602_CHECKPOINT_IO"], args.output,
                        "--step", str(step)], check=True)

    train_lm.main(full_config(args.arm, args.data.resolve(), args.output), checkpoint_callback=archive)
