import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from marin_dna_evals.model.evo2 import compute_evo2_bundle, main


@pytest.mark.parametrize("timed", [False, True])
def test_local_checkpoint_and_two_strands(tmp_path, monkeypatch, timed):
    loads = []
    calls = []

    class ToyEvo:
        def __init__(self, name, local_path):
            loads.append((name, local_path))
            self.tokenizer = SimpleNamespace(
                tokenize=lambda seq: ["ACGT".index(base) for base in seq]
            )
            self.model = torch.nn.Sequential()
            self.model.add_module("norm", torch.nn.Linear(1, 1))

        def __call__(self, ids, **kwargs):
            calls.append(len(ids))
            # Constant log probabilities yield exact zero LLR and JSD.
            return (torch.zeros((*ids.shape, 4)),), {"norm": ids.float().unsqueeze(-1)}

    monkeypatch.setitem(sys.modules, "evo2", SimpleNamespace(Evo2=ToyEvo))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    fasta = tmp_path / "reference.fa"
    fasta.write_text(">1\nAAACGTACGTAA\n")
    variants = pd.DataFrame(
        {"chrom": [1, 1], "pos": [4, 5], "ref": ["C", "G"], "alt": ["T", "C"]}
    )
    checkpoint = tmp_path / "local.pt"
    result = compute_evo2_bundle(
        "test-model",
        variants,
        fasta,
        window_size=4,
        batch_size=1,
        return_embeddings=True,
        checkpoint=checkpoint,
        timings=tmp_path if timed else None,
    )
    assert loads == [("test-model", str(checkpoint))]
    assert calls == [2] * (6 if timed else 4)
    assert (
        (result[["llr", "llr_fwd", "llr_rev", "next_token_jsd_mean"]] == 0).all().all()
    )
    for field in ("emb_ref", "emb_alt"):
        assert np.stack(result[field]).dtype == np.float32
        np.testing.assert_array_equal(np.stack(result[field]), [[1.5], [1.5]])
    for strand in "+-":
        path = tmp_path / f"strand-{strand}.json"
        assert path.exists() == timed
        if timed:
            record = json.loads(path.read_text())
            assert [n for n, _ in record["batches"]] == [1, 1]
            assert record["seconds"] >= 0 and record["warmup_seconds"] >= 0

    fractional = variants.assign(pos=[4.5, 5.0])
    with pytest.raises(TypeError, match="integer position"):
        compute_evo2_bundle("test-model", fractional, fasta, checkpoint=checkpoint)


def test_reject_output_alias_before_loading_model(tmp_path, monkeypatch):
    path = str(tmp_path / "input")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--variants",
            path,
            "--output",
            path,
            "--model",
            "test",
            "--reference",
            "reference.fa",
            "--checkpoint",
            "weights.pt",
            "--batch-size",
            "1",
        ],
    )
    with pytest.raises(SystemExit):
        main()
