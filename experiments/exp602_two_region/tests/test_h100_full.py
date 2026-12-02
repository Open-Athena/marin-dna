import asyncio
from pathlib import Path

import numpy as np

from experiments.two_region.experiment import ARMS, DATA, UPDATES, reference
from experiments.two_region.h100_full import SequenceRows, full_config


def test_fixed_rows_match_reference_for_repeated_shuffled_examples(tmp_path):
    raw = [("AaCGNtxyzY" * 26)[:255], ("tNaG" * 64)[:255]]
    path = tmp_path / "sequences"
    path.write_bytes("".join(raw).encode("ascii"))
    tokenizer = full_config("balanced", tmp_path, str(tmp_path)).data.the_tokenizer
    rows = SequenceRows(path, tokenizer)
    got = asyncio.run(rows.get_batch([1, 0, 1]))
    expect = reference.TRAIN_FORMAT.build_preprocessor(tokenizer)([{"seq": raw[i]} for i in (1, 0, 1)])
    for actual, wanted in zip(got, expect, strict=True):
        for key in ("input_ids", "loss_weight"):
            np.testing.assert_array_equal(actual[key], wanted[key])


def test_full_arm_device_batch_and_training_inputs(tmp_path):
    import json
    manifest = json.loads((Path(__file__).resolve().parents[1] / "h100/shards.json").read_text())
    for name, spec in manifest.items():
        assert spec["revision"] == DATA[name][1]
        assert len({s["path"] for s in spec["shards"]}) == 64
        assert all(len(s["sha256"]) == 64 for s in spec["shards"])
    for arm, weights in ARMS.items():
        config = full_config(arm, tmp_path, str(tmp_path))
        assert config.data.train_weights == weights
        assert config.trainer.train_batch_size == 8192
        assert config.trainer.per_device_parallelism * 4 * 64 == config.trainer.train_batch_size
        assert config.trainer.num_train_steps == 11000
        assert config.hf_export_labels == tuple(n - 1 for n in UPDATES)
