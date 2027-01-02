"""Lossless DCP-to-HuggingFace checkpoint exporter, verifier, and HF publisher for mdna2."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import count_parameters
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.models.bimamba_moe.tokenization import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    STITCH_TOKEN_ID,
    VOCAB_SIZE,
    VOCAB_TOKENS,
    encode_dna,
)
from marin_dna.training.checkpointing import (
    load_dcp_state_from_uri,
    read_text_from_uri,
)
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import Replace, Sequence
from tokenizers.pre_tokenizers import Split
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_STREAM_CHUNK_BYTES = 8 * 1024 * 1024
_PROBE_SEQUENCE = (
    "ATGCTAGCTAGCATGCATCGATCGATGCTAGCTAGCATGC"
    "CGATCGATGCTAGCTAGCATGCATCGATCGATGCTAGCTA"
    "GCATGCATCGATCGATGCTAGCTAGCATGCATCGATCGAT"
    "GCTAGCTA"
)  # 128 bp (exact multiple of chunk_size=128)
_TOKENIZER_PARITY_SEQUENCE = "AcgtN@bdkmrsvwxyBDHIKMRSVWXYi\nACGT"


def build_hf_tokenizer() -> PreTrainedTokenizerFast:
    """Build a portable HF PreTrainedTokenizerFast matching marin_dna tokenization."""
    vocab = {tok: idx for idx, tok in enumerate(VOCAB_TOKENS)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="N"))
    normalizers = [
        Replace("a", "A"),
        Replace("c", "C"),
        Replace("g", "G"),
        Replace("t", "T"),
        Replace("n", "N"),
    ]
    for code in "BDHIKMRSVWXY":
        normalizers.append(Replace(code, "N"))
        normalizers.append(Replace(code.lower(), "N"))
    # Map single-char control symbols last so their lowercase tags remain intact.
    normalizers.append(Replace("@", "<stitch>"))
    normalizers.append(Replace("\n", "<eos>"))
    tok.normalizer = Sequence(normalizers)
    tok.pre_tokenizer = Split(Regex(r"<[a-z0-9_]+>|."), behavior="isolated")

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        mask_token="<mask>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="N",
        additional_special_tokens=["<stitch>"],
    )
    if len(fast) != VOCAB_SIZE:
        raise RuntimeError(f"Expected tokenizer vocab size {VOCAB_SIZE}, got {len(fast)}")
    if (
        fast.pad_token_id != PAD_TOKEN_ID
        or fast.mask_token_id != MASK_TOKEN_ID
        or fast.bos_token_id != BOS_TOKEN_ID
        or fast.eos_token_id != EOS_TOKEN_ID
        or fast.convert_tokens_to_ids("<stitch>") != STITCH_TOKEN_ID
    ):
        raise RuntimeError("Tokenizer special token IDs do not match marin_dna constants")
    return fast


def build_model_config(
    *,
    hidden_size: int | None = None,
    config_json_path: Path | None = None,
) -> BiMamba2MoeConfig:
    """Construct the architectural BiMamba2MoeConfig from width or an explicit JSON file."""
    if config_json_path is not None:
        raw = json.loads(config_json_path.read_text(encoding="utf-8"))
        return BiMamba2MoeConfig(**raw)
    if hidden_size is None:
        raise ValueError("Specify either hidden_size or config_json_path")
    spec = ScalingHeuristic().build_model_spec(hidden_size)
    return BiMamba2MoeConfig.from_spec(spec)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    contig = tensor.detach().cpu().contiguous()
    raw_bytes = contig.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_STREAM_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    """Compute shape, dtype, finiteness, and exact byte SHA-256 for every tensor."""
    fingerprints: dict[str, dict[str, Any]] = {}
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        fingerprints[key] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": int(tensor.numel()),
            "all_finite": bool(torch.isfinite(tensor).all().item()),
            "sha256": _tensor_sha256(tensor),
        }
    return fingerprints


def _read_parent_latest_json(source_uri: str) -> dict[str, Any] | None:
    uri = source_uri.rstrip("/")
    if "/" not in uri:
        return None
    parent, leaf = uri.rsplit("/", 1)
    if _STEP_DIR_RE.fullmatch(leaf) is None:
        return None
    raw = read_text_from_uri(f"{parent}/latest.json")
    if raw is None:
        return None
    return dict(json.loads(raw))


def load_dcp_weights_into_model(
    model: BiMamba2MoeForMaskedLM,
    source_uri: str,
) -> dict[str, Any]:
    """Load weights-only DCP tensors into ``model`` using strict metadata validation."""
    model_sd: dict[str, torch.Tensor] = {
        k: v.detach().clone().cpu() for k, v in model.state_dict().items()
    }
    meta_target: dict[str, Any] = {
        "step": 0,
        "total_tokens": 0,
        "total_flops": 0.0,
    }
    observed_info: dict[str, Any] = {}

    def _validate_metadata(metadata: Any) -> None:
        sdm = getattr(metadata, "state_dict_metadata", {})
        dcp_model_keys = {
            k.removeprefix("app.model."): v for k, v in sdm.items() if k.startswith("app.model.")
        }
        expected_keys = set(model_sd.keys())
        actual_keys = set(dcp_model_keys.keys())
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing or extra:
            raise ValueError(
                f"DCP model key mismatch for {source_uri}: "
                f"missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})"
            )
        for key, target_tensor in model_sd.items():
            entry = dcp_model_keys[key]
            dcp_size = tuple(getattr(entry, "size", ()))
            if dcp_size != tuple(target_tensor.shape):
                raise ValueError(
                    f"DCP shape mismatch for {key}: checkpoint={dcp_size}, "
                    f"model={tuple(target_tensor.shape)}"
                )
            dcp_dtype = getattr(getattr(entry, "properties", None), "dtype", None)
            if dcp_dtype is not None and dcp_dtype != target_tensor.dtype:
                model_sd[key] = target_tensor.to(dtype=dcp_dtype)

        prefixes = sorted({".".join(k.split(".")[:2]) for k in sdm if "." in k})
        observed_info["dcp_prefixes"] = prefixes
        observed_info["num_dcp_model_keys"] = len(dcp_model_keys)
        observed_info["has_app_meta"] = all(
            f"app.meta.{m}" in sdm for m in ("step", "total_tokens", "total_flops")
        )

    request_sd: dict[str, Any] = {"app": {"model": model_sd}}

    def _prepare(metadata: Any) -> None:
        _validate_metadata(metadata)
        if observed_info.get("has_app_meta"):
            request_sd["app"]["meta"] = meta_target

    load_dcp_state_from_uri(
        request_sd,
        source_uri,
        prepare_with_metadata=_prepare,
    )

    incompat = model.load_state_dict(model_sd, strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected strict load mismatch: {incompat}")

    dcp_meta: dict[str, Any] = {
        "dcp_prefixes": observed_info.get("dcp_prefixes", []),
        "num_dcp_model_keys": observed_info.get("num_dcp_model_keys", len(model_sd)),
    }
    if "meta" in request_sd["app"]:
        loaded_meta = request_sd["app"]["meta"]
        dcp_meta["step"] = int(loaded_meta["step"])
        dcp_meta["total_tokens"] = int(loaded_meta["total_tokens"])
        dcp_meta["total_flops"] = float(loaded_meta["total_flops"])
    return dcp_meta


def verify_hf_export(
    export_dir: Path,
    *,
    expected_config: BiMamba2MoeConfig,
    expected_fingerprints: dict[str, dict[str, Any]],
    probe_input_ids: torch.Tensor,
    expected_logits: torch.Tensor,
) -> dict[str, Any]:
    """Verify lossless HF reload of config, weights, forward pass, and tokenizer."""
    reloaded_cfg = AutoConfig.from_pretrained(export_dir)
    if not isinstance(reloaded_cfg, BiMamba2MoeConfig):
        raise TypeError(f"Expected BiMamba2MoeConfig, got {type(reloaded_cfg)}")
    if reloaded_cfg.to_spec() != expected_config.to_spec():
        raise RuntimeError(
            f"Reloaded config spec differs: {reloaded_cfg.to_spec()} != {expected_config.to_spec()}"
        )

    reloaded = BiMamba2MoeForMaskedLM.from_pretrained(export_dir)
    reloaded.eval()
    reloaded_sd = reloaded.state_dict()
    reloaded_fps = fingerprint_state_dict(reloaded_sd)

    if set(reloaded_fps.keys()) != set(expected_fingerprints.keys()):
        raise RuntimeError("Reloaded state_dict keys do not match source DCP keys")

    non_finite_keys: list[str] = []
    mismatched_keys: list[str] = []
    dtypes: set[str] = set()
    for key, exp_fp in expected_fingerprints.items():
        got_fp = reloaded_fps[key]
        dtypes.add(got_fp["dtype"])
        if not got_fp["all_finite"]:
            non_finite_keys.append(key)
        if (
            got_fp["shape"] != exp_fp["shape"]
            or got_fp["dtype"] != exp_fp["dtype"]
            or got_fp["sha256"] != exp_fp["sha256"]
        ):
            mismatched_keys.append(key)

    if non_finite_keys:
        raise RuntimeError(
            f"Non-finite tensors detected in reloaded HF export: {non_finite_keys[:5]}"
        )
    if mismatched_keys:
        raise RuntimeError(f"Tensor byte mismatch after HF reload: {mismatched_keys[:5]}")

    with torch.no_grad():
        reloaded_out = reloaded(input_ids=probe_input_ids)
    reloaded_logits = reloaded_out.logits.detach().cpu()
    if not bool(torch.isfinite(reloaded_logits).all().item()):
        raise RuntimeError("Reloaded forward pass produced non-finite logits")
    max_abs_diff = float((reloaded_logits - expected_logits).abs().max().item())
    exact_logits_match = bool(torch.equal(reloaded_logits, expected_logits))
    if not exact_logits_match:
        raise RuntimeError(
            f"Forward pass logits differ after HF reload: max_abs_diff={max_abs_diff}"
        )

    reloaded_tok = AutoTokenizer.from_pretrained(export_dir)
    expected_ids = encode_dna(_TOKENIZER_PARITY_SEQUENCE).input_ids.tolist()
    got_ids = reloaded_tok.encode(_TOKENIZER_PARITY_SEQUENCE, add_special_tokens=False)
    mask_ids = reloaded_tok.encode("AC<mask>GT", add_special_tokens=False)
    if got_ids != expected_ids or mask_ids != [5, 6, MASK_TOKEN_ID, 7, 8]:
        raise RuntimeError(
            f"Tokenizer parity failed: got={got_ids}, expected={expected_ids}, mask={mask_ids}"
        )

    total_params = sum(int(p.numel()) for p in reloaded.parameters())
    total_state_elems = sum(int(v["numel"]) for v in reloaded_fps.values())
    return {
        "passed": True,
        "num_state_dict_tensors": len(reloaded_fps),
        "total_params": total_params,
        "total_state_elements": total_state_elems,
        "dtypes": sorted(dtypes),
        "all_finite": True,
        "exact_tensor_sha256_match": True,
        "forward_probe_seq_len": int(probe_input_ids.shape[1]),
        "forward_logits_shape": list(reloaded_logits.shape),
        "forward_logits_max_abs_diff": max_abs_diff,
        "forward_logits_exact_match": exact_logits_match,
        "forward_logits_sha256": _tensor_sha256(reloaded_logits),
        "tokenizer_vocab_size": len(reloaded_tok),
        "tokenizer_parity_exact": True,
    }


def _upload_directory_to_s3(local_dir: Path, target_uri: str) -> list[dict[str, Any]]:
    from rigging.filesystem.storage_path import StoragePath

    base_uri = target_uri.rstrip("/")
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    # Upload provenance.json last so it serves as the atomic completion marker.
    ordered_files = [p for p in files if p.name != "provenance.json"] + [
        p for p in files if p.name == "provenance.json"
    ]
    uploaded: list[dict[str, Any]] = []
    for local_path in ordered_files:
        rel = local_path.relative_to(local_dir).as_posix()
        dst_uri = f"{base_uri}/{rel}"
        with local_path.open("rb") as src_fh, StoragePath(dst_uri).open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=_STREAM_CHUNK_BYTES)
        sp = StoragePath(dst_uri)
        if not sp.exists():
            raise RuntimeError(f"Uploaded file missing on S3: {dst_uri}")
        expected_size = local_path.stat().st_size
        remote_size = sp.size()
        if remote_size != expected_size:
            raise RuntimeError(
                f"Uploaded size mismatch for {dst_uri}: "
                f"expected={expected_size}, remote={remote_size}"
            )
        uploaded.append({"rel_path": rel, "uri": dst_uri, "bytes": expected_size})
    return uploaded


def _download_directory_from_s3(source_uri: str, local_dir: Path) -> None:
    from rigging.filesystem.storage_path import StoragePath

    base_uri = source_uri.rstrip("/")
    src_root = StoragePath(base_uri)
    local_dir.mkdir(parents=True, exist_ok=True)
    for dirpath, _dirnames, filenames in src_root.walk():
        dir_str = str(dirpath).rstrip("/")
        rel_dir = "" if len(dir_str) <= len(base_uri) else dir_str[len(base_uri) :].lstrip("/")
        for fname in sorted(filenames):
            rel = f"{rel_dir}/{fname}".lstrip("/")
            dst_path = local_dir / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with (
                StoragePath(str(dirpath / fname)).open("rb") as src_fh,
                dst_path.open("wb") as dst_fh,
            ):
                shutil.copyfileobj(src_fh, dst_fh, length=_STREAM_CHUNK_BYTES)


def publish_hf_directory(
    local_dir: Path,
    *,
    hf_bucket_id: str | None = None,
    hf_bucket_prefix: str = "",
    hf_fallback_repo: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Publish a verified local HF checkpoint directory to HF Storage Bucket or fallback repo."""
    from huggingface_hub import HfApi

    if token is None:
        from rigging.secrets import require_secret

        token = require_secret("HF_TOKEN")

    api = HfApi(token=token)
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"No files found to publish in {local_dir}")

    bucket_error: str | None = None
    if hf_bucket_id is not None:
        prefix = hf_bucket_prefix.strip("/")
        try:
            api.create_bucket(
                bucket_id=hf_bucket_id,
                visibility="public",
                exist_ok=True,
                token=token,
            )
            path_pairs: list[tuple[Path, str]] = [
                (
                    p,
                    f"{prefix}/{p.relative_to(local_dir).as_posix()}"
                    if prefix
                    else p.relative_to(local_dir).as_posix(),
                )
                for p in files
            ]
            add_pairs: list[tuple[str | Path | bytes, str]] = [(p, r) for p, r in path_pairs]
            api.batch_bucket_files(bucket_id=hf_bucket_id, add=add_pairs, token=token)
            remote_items = list(
                api.list_bucket_tree(
                    hf_bucket_id,
                    prefix=f"{prefix}/" if prefix else None,
                    recursive=True,
                    token=token,
                )
            )
            remote_sizes = {
                getattr(it, "path", ""): getattr(it, "size", None)
                for it in remote_items
                if getattr(it, "type", None) == "file"
            }
            for local_p, remote_p in path_pairs:
                expected_size = local_p.stat().st_size
                if remote_sizes.get(remote_p) != expected_size:
                    raise RuntimeError(
                        f"HF bucket verification mismatch for {remote_p}: "
                        f"expected={expected_size}, got={remote_sizes.get(remote_p)}"
                    )
            return {
                "target_kind": "hf_bucket",
                "bucket_id": hf_bucket_id,
                "prefix": prefix,
                "uri": f"hf://buckets/{hf_bucket_id}/{prefix}/"
                if prefix
                else f"hf://buckets/{hf_bucket_id}/",
                "num_files": len(add_pairs),
                "total_bytes": sum(p.stat().st_size for p in files),
                "verified": True,
            }
        except Exception as exc:
            if hf_fallback_repo is None:
                raise
            bucket_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "HF bucket upload to %s failed (%s); falling back to model repo %s",
                hf_bucket_id,
                bucket_error,
                hf_fallback_repo,
            )

    if hf_fallback_repo is None:
        raise ValueError("Specify hf_bucket_id and/or hf_fallback_repo to publish to HF")

    api.create_repo(
        repo_id=hf_fallback_repo,
        repo_type="model",
        private=False,
        exist_ok=True,
        token=token,
    )
    commit_info = api.upload_folder(
        folder_path=str(local_dir),
        repo_id=hf_fallback_repo,
        repo_type="model",
        commit_message="Upload verified mdna2 checkpoint export",
        token=token,
    )
    return {
        "target_kind": "hf_model_repo",
        "repo_id": hf_fallback_repo,
        "commit_oid": getattr(commit_info, "oid", None),
        "bucket_error": bucket_error,
        "num_files": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
        "verified": True,
    }


def _serialize_parameter_census(config: BiMamba2MoeConfig) -> dict[str, Any]:
    census = count_parameters(config.to_spec())
    return {
        "active_matmul_conv_params": int(census.active_matmul_conv_params),
        "active_non_embed_params": int(census.active_non_embed_params),
        "active_params": int(census.active_params),
        "total_params": int(census.total_params),
        "dense_equiv_params": float(census.dense_equiv_params),
    }


def _current_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def export_dcp_to_hf(
    *,
    source_uri: str,
    target_uri: str,
    config: BiMamba2MoeConfig,
    extra_provenance: dict[str, Any] | None = None,
    hf_bucket_id: str | None = None,
    hf_bucket_prefix: str = "",
    hf_fallback_repo: str | None = None,
) -> dict[str, Any]:
    """Export a weights-only mdna2 DCP checkpoint to HF format, verify, stage, and optionally publish."""
    t0 = time.monotonic()
    latest_json = _read_parent_latest_json(source_uri)

    logger.info(
        "Building model (hidden_size=%d, layers=%d)",
        config.hidden_size,
        config.num_hidden_layers,
    )
    model = BiMamba2MoeForMaskedLM(config)
    model.eval()

    logger.info("Loading DCP weights from %s", source_uri)
    dcp_meta = load_dcp_weights_into_model(model, source_uri)

    fingerprints = fingerprint_state_dict(model.state_dict())
    non_finite = [k for k, v in fingerprints.items() if not v["all_finite"]]
    if non_finite:
        raise RuntimeError(f"Source DCP contains non-finite tensors: {non_finite[:5]}")

    probe_ids_np = encode_dna(_PROBE_SEQUENCE).input_ids
    probe_input_ids = torch.as_tensor(np.expand_dims(probe_ids_np, axis=0), dtype=torch.long)
    with torch.no_grad():
        expected_logits = model(input_ids=probe_input_ids).logits.detach().cpu()
    if not bool(torch.isfinite(expected_logits).all().item()):
        raise RuntimeError("Source DCP forward pass produced non-finite logits")

    is_s3_target = target_uri.startswith("s3://")
    tmp_ctx = tempfile.TemporaryDirectory(prefix="mdna2_hf_export_") if is_s3_target else None
    try:
        export_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(target_uri)
        export_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Saving HF model and tokenizer to %s", export_dir)
        model.save_pretrained(export_dir, safe_serialization=True)
        tokenizer = build_hf_tokenizer()
        tokenizer.save_pretrained(export_dir)

        # Free source model before reloading to keep peak CPU RAM bounded (~10 GB for d=768).
        del model
        gc.collect()

        logger.info("Verifying lossless HF reload from %s", export_dir)
        verification = verify_hf_export(
            export_dir,
            expected_config=config,
            expected_fingerprints=fingerprints,
            probe_input_ids=probe_input_ids,
            expected_logits=expected_logits,
        )

        file_manifest = [
            {
                "rel_path": p.relative_to(export_dir).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": _file_sha256(p),
            }
            for p in sorted(export_dir.rglob("*"))
            if p.is_file() and p.name != "provenance.json"
        ]

        provenance: dict[str, Any] = {
            "schema_version": "mdna2-hf-checkpoint-provenance-v1",
            "exported_at_unix": time.time(),
            "export_git_sha": _current_git_sha(),
            "source_dcp_uri": source_uri.rstrip("/"),
            "target_hf_uri": target_uri.rstrip("/"),
            "source_git_sha": (latest_json or {}).get("git_sha", ""),
            "source_latest_json": latest_json,
            "dcp_meta": dcp_meta,
            "model_config": config.to_dict(),
            "parameter_census": _serialize_parameter_census(config),
            "verification": verification,
            "files": file_manifest,
        }
        if extra_provenance:
            provenance["metadata"] = extra_provenance

        (export_dir / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        uploaded: list[dict[str, Any]] | None = None
        if is_s3_target:
            logger.info("Uploading verified HF export to %s", target_uri)
            uploaded = _upload_directory_to_s3(export_dir, target_uri)

        hf_publish: dict[str, Any] | None = None
        if hf_bucket_id is not None or hf_fallback_repo is not None:
            logger.info("Publishing verified HF export to Hugging Face")
            hf_publish = publish_hf_directory(
                export_dir,
                hf_bucket_id=hf_bucket_id,
                hf_bucket_prefix=hf_bucket_prefix,
                hf_fallback_repo=hf_fallback_repo,
            )

        elapsed = time.monotonic() - t0
        result: dict[str, Any] = {
            "status": "ok",
            "elapsed_seconds": round(elapsed, 2),
            "source_dcp_uri": provenance["source_dcp_uri"],
            "target_hf_uri": provenance["target_hf_uri"],
            "source_git_sha": provenance["source_git_sha"],
            "dcp_meta": dcp_meta,
            "verification": verification,
            "files": file_manifest,
        }
        if uploaded is not None:
            result["uploaded_s3_objects"] = uploaded
        if hf_publish is not None:
            result["hf_publish"] = hf_publish
        return result
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def publish_staged_hf_export(
    *,
    staged_uri: str,
    hf_bucket_id: str | None = None,
    hf_bucket_prefix: str = "",
    hf_fallback_repo: str | None = None,
) -> dict[str, Any]:
    """Verify and publish an already-staged HF export directory (S3 or local) to Hugging Face."""
    t0 = time.monotonic()
    is_s3 = staged_uri.startswith("s3://")
    tmp_ctx = tempfile.TemporaryDirectory(prefix="mdna2_hf_publish_") if is_s3 else None
    try:
        local_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(staged_uri)
        if is_s3:
            logger.info("Downloading staged HF export from %s", staged_uri)
            _download_directory_from_s3(staged_uri, local_dir)

        prov_path = local_dir / "provenance.json"
        if not prov_path.exists():
            raise FileNotFoundError(f"Missing provenance.json in staged export {staged_uri}")
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
        for entry in provenance.get("files", []):
            fp = local_dir / entry["rel_path"]
            if not fp.exists():
                raise FileNotFoundError(f"Missing staged file {entry['rel_path']}")
            if fp.stat().st_size != entry["bytes"] or _file_sha256(fp) != entry["sha256"]:
                raise RuntimeError(f"Staged file checksum mismatch for {entry['rel_path']}")

        hf_publish = publish_hf_directory(
            local_dir,
            hf_bucket_id=hf_bucket_id,
            hf_bucket_prefix=hf_bucket_prefix,
            hf_fallback_repo=hf_fallback_repo,
        )
        return {
            "status": "ok",
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "staged_uri": staged_uri.rstrip("/"),
            "hf_publish": hf_publish,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _parse_extra_provenance(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped.startswith("{"):
        return dict(json.loads(stripped))
    candidate = Path(raw)
    if candidate.is_file():
        return dict(json.loads(candidate.read_text(encoding="utf-8")))
    raise FileNotFoundError(f"Provenance JSON path does not exist: {raw}")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Export a weights-only mdna2 DCP checkpoint to HF format, verify, and publish."
    )
    parser.add_argument(
        "--source-uri",
        required=True,
        help="Source DCP step directory (or staged HF dir when --publish-only is set)",
    )
    parser.add_argument(
        "--target-uri",
        default=None,
        help="Target HF output directory (local or s3://); required unless --publish-only",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=None,
        help="Model width for ScalingHeuristic spec",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help="Explicit BiMamba2MoeConfig JSON file",
    )
    parser.add_argument(
        "--provenance-json",
        default=None,
        help="Optional JSON string or file path with extra metadata for provenance.json",
    )
    parser.add_argument(
        "--hf-bucket-id",
        default=None,
        help="Optional HF Storage Bucket ID (e.g. open-athena/marin-dna)",
    )
    parser.add_argument(
        "--hf-bucket-prefix",
        default="",
        help="Prefix path inside the HF Storage Bucket",
    )
    parser.add_argument(
        "--hf-fallback-repo",
        default=None,
        help="Optional public HF model repo fallback if bucket upload fails",
    )
    parser.add_argument(
        "--publish-only",
        action="store_true",
        help="Verify an already-staged HF export at --source-uri and publish to HF",
    )
    parser.add_argument(
        "--receipt-path",
        type=Path,
        default=None,
        help="Optional local path to write the structured export receipt JSON",
    )
    args = parser.parse_args(argv)

    if args.publish_only:
        result = publish_staged_hf_export(
            staged_uri=args.source_uri,
            hf_bucket_id=args.hf_bucket_id,
            hf_bucket_prefix=args.hf_bucket_prefix,
            hf_fallback_repo=args.hf_fallback_repo,
        )
    else:
        if not args.target_uri:
            parser.error("--target-uri is required unless --publish-only is set")
        config = build_model_config(
            hidden_size=args.hidden_size,
            config_json_path=args.config_json,
        )
        extra_provenance = _parse_extra_provenance(args.provenance_json)
        result = export_dcp_to_hf(
            source_uri=args.source_uri,
            target_uri=args.target_uri,
            config=config,
            extra_provenance=extra_provenance,
            hf_bucket_id=args.hf_bucket_id,
            hf_bucket_prefix=args.hf_bucket_prefix,
            hf_fallback_repo=args.hf_fallback_repo,
        )

    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.receipt_path is not None:
        args.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_path.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
