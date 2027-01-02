"""Unit and synthetic round-trip tests for DCP-to-HF checkpoint export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from export_checkpoint import (
    build_hf_tokenizer,
    export_dcp_to_hf,
    main,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import (
    BiMamba2MoeConfig,
)
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeForMaskedLM,
)
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.models.bimamba_moe.tokenization import (
    MASK_TOKEN_ID,
    VOCAB_SIZE,
    encode_dna,
)
from marin_dna.training.checkpointing import (
    TrainingStateful,
    save_dcp_checkpoint,
)
from transformers import AutoTokenizer


def _tiny_config(num_hidden_layers: int = 2) -> BiMamba2MoeConfig:
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=num_hidden_layers,
        num_heads=4,
        head_dim=64,
        expand=2,
        d_state=32,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=8,
        num_experts_per_token=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    return BiMamba2MoeConfig.from_spec(spec)


def _save_synthetic_dcp(
    ckpt_root: Path, config: BiMamba2MoeConfig
) -> tuple[BiMamba2MoeForMaskedLM, str]:
    torch.manual_seed(123)
    model = BiMamba2MoeForMaskedLM(config)
    with torch.no_grad():
        model.model.layers[0].moe.update_qb_bias(torch.linspace(-0.75, 0.75, config.num_experts))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Run one dummy step so optimizer state tensors exist in the DCP checkpoint.
    x = torch.randint(5, 10, (2, 32))
    out = model(input_ids=x, labels=x)
    assert out.loss is not None
    out.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    stateful = TrainingStateful(
        model=model,
        optimizer=optimizer,
        step=30000,
        total_tokens=125_829_120_000,
        total_flops=8.604228243161088e19,
    )
    commit = save_dcp_checkpoint(
        stateful,
        str(ckpt_root),
        git_sha="454d1bad7f423f4bd3b7bc2285d48bd13069b4de",
        rank=0,
    )
    model.eval()
    return model, commit.checkpoint_uri


def test_hf_tokenizer_matches_encode_dna_roundtrip(tmp_path: Path) -> None:
    tok = build_hf_tokenizer()
    save_dir = tmp_path / "tok"
    tok.save_pretrained(save_dir)
    reloaded = AutoTokenizer.from_pretrained(save_dir)

    assert len(reloaded) == VOCAB_SIZE
    seq = "AcgtN@bdkmrsvwxyBDHIKMRSVWXYi\nACGTacgt"
    assert reloaded.encode(seq, add_special_tokens=False) == encode_dna(seq).input_ids.tolist()
    assert reloaded.encode("AC<mask>GT", add_special_tokens=False) == [5, 6, MASK_TOKEN_ID, 7, 8]


def test_dcp_to_hf_export_roundtrip_is_bit_exact_and_records_provenance(
    tmp_path: Path,
) -> None:
    config = _tiny_config(num_hidden_layers=2)
    ckpt_root = tmp_path / "dcp_root"
    source_model, step_uri = _save_synthetic_dcp(ckpt_root, config)

    hf_out = tmp_path / "hf_export"
    extra_meta = {
        "originating_issue": "#659",
        "run_id": "d768_t128b-wsd-m1p25",
        "val_loss": 1.06931,
    }
    result = export_dcp_to_hf(
        source_uri=step_uri,
        target_uri=str(hf_out),
        config=config,
        extra_provenance=extra_meta,
    )

    assert result["status"] == "ok"
    assert result["source_git_sha"] == "454d1bad7f423f4bd3b7bc2285d48bd13069b4de"
    assert result["dcp_meta"]["step"] == 30000
    assert result["dcp_meta"]["total_tokens"] == 125_829_120_000
    assert result["verification"]["passed"] is True
    assert result["verification"]["exact_tensor_sha256_match"] is True
    assert result["verification"]["forward_logits_max_abs_diff"] == 0.0
    assert result["verification"]["tokenizer_parity_exact"] is True

    for expected_file in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "provenance.json",
    ):
        assert (hf_out / expected_file).exists(), expected_file

    provenance = json.loads((hf_out / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["metadata"] == extra_meta
    assert provenance["source_git_sha"] == "454d1bad7f423f4bd3b7bc2285d48bd13069b4de"
    assert provenance["parameter_census"]["total_params"] == sum(
        p.numel() for p in source_model.parameters()
    )

    # Reload via HF from_pretrained and verify bit-exact parity against the original model.
    reloaded = BiMamba2MoeForMaskedLM.from_pretrained(hf_out)
    reloaded.eval()
    probe = torch.randint(5, 10, (2, 64))
    with torch.no_grad():
        logits_src = source_model(input_ids=probe).logits
        logits_hf = reloaded(input_ids=probe).logits
    torch.testing.assert_close(logits_hf, logits_src, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        reloaded.model.layers[0].moe.router_bias,
        source_model.model.layers[0].moe.router_bias,
        atol=0.0,
        rtol=0.0,
    )


def test_dcp_to_hf_export_rejects_mismatched_architecture(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "dcp_root"
    _, step_uri = _save_synthetic_dcp(ckpt_root, _tiny_config(num_hidden_layers=2))

    wrong_config = _tiny_config(num_hidden_layers=3)
    with pytest.raises(ValueError, match="DCP model key mismatch"):
        export_dcp_to_hf(
            source_uri=step_uri,
            target_uri=str(tmp_path / "hf_out"),
            config=wrong_config,
        )


def test_cli_export_writes_receipt_json(tmp_path: Path) -> None:
    config = _tiny_config(num_hidden_layers=2)
    ckpt_root = tmp_path / "dcp_root"
    _, step_uri = _save_synthetic_dcp(ckpt_root, config)

    cfg_path = tmp_path / "tiny_config.json"
    cfg_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    hf_out = tmp_path / "hf_cli_out"
    receipt_path = tmp_path / "receipt.json"

    rc = main(
        [
            "--source-uri",
            step_uri,
            "--target-uri",
            str(hf_out),
            "--config-json",
            str(cfg_path),
            "--provenance-json",
            json.dumps({"originating_issue": "#659", "description": "x" * 300}),
            "--receipt-path",
            str(receipt_path),
        ]
    )
    assert rc == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["verification"]["passed"] is True
    assert receipt["dcp_meta"]["step"] == 30000
