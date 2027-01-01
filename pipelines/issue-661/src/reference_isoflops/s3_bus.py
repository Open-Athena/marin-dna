"""Single-writer-per-key S3 (or local directory) bus and CoreWeave S3 session."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class SsoExpiredError(RuntimeError):
    """Raised when cloudflared Iris SSO token is missing or expired."""


class CoreWeaveS3Session:
    """Manage auto-renewed temporary CoreWeave S3 credentials outside Iris jobs."""

    def __init__(
        self,
        *,
        iris_cmd: tuple[str, ...] = (
            "uvx",
            "--from",
            "marin-iris",
            "--with",
            "marin-finelog==0.2.101.dev50424389447",
            "iris",
        ),
        refresh_margin_seconds: float = 900.0,
        duration_seconds: int = 36000,
    ) -> None:
        self._iris_cmd = iris_cmd
        self._refresh_margin = float(refresh_margin_seconds)
        self._duration_seconds = int(duration_seconds)
        self._creds_path: Path | None = None
        self._expires_epoch: float = 0.0
        self._in_iris_job = bool(
            os.environ.get("IRIS_TASK_ID")
            or os.environ.get("IRIS_JOB_ID")
            or os.environ.get("AWS_EC2_METADATA_DISABLED") == "false"
        )

    @staticmethod
    def check_cloudflared_token() -> bool:
        """Return True iff cached cloudflared JWT for https://iris.oa.dev is present."""
        cf_bin = Path.home() / ".local" / "bin" / "cloudflared"
        exe = str(cf_bin) if cf_bin.is_file() else "cloudflared"
        try:
            proc = subprocess.run(
                [exe, "access", "token", "-app=https://iris.oa.dev"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return proc.returncode == 0 and proc.stdout.strip().startswith("eyJ")
        except (OSError, subprocess.SubprocessError):
            return False

    def ensure_credentials(self, *, force: bool = False) -> None:
        """Mint or refresh CoreWeave S3 credentials when running outside an Iris job."""
        if self._in_iris_job:
            return
        now = time.time()
        if (
            not force
            and self._creds_path is not None
            and self._creds_path.is_file()
            and (self._expires_epoch - now) > self._refresh_margin
        ):
            return

        if not self.check_cloudflared_token():
            raise SsoExpiredError(
                "cloudflared SSO token for https://iris.oa.dev is missing or expired"
            )

        proc = subprocess.run(
            [
                *self._iris_cmd,
                "--cluster=marin",
                "auth",
                "cw-s3-creds",
                "--duration",
                str(self._duration_seconds),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            proc = subprocess.run(
                [*self._iris_cmd, "--cluster=marin", "auth", "cw-s3-creds"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"iris auth cw-s3-creds failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )

        raw = proc.stdout
        brace = raw.find("{")
        if brace < 0:
            raise RuntimeError(f"Unexpected cw-s3-creds output: {raw[:200]!r}")
        payload = json.loads(raw[brace:])

        if self._creds_path is None:
            fd, name = tempfile.mkstemp(prefix="marin_cw_exp659_", suffix=".ini")
            os.close(fd)
            self._creds_path = Path(name)
            os.chmod(self._creds_path, 0o600)

        lines = [
            "[coreweave]",
            f"aws_access_key_id={payload['AccessKeyId']}",
            f"aws_secret_access_key={payload['SecretAccessKey']}",
        ]
        if payload.get("SessionToken"):
            lines.append(f"aws_session_token={payload['SessionToken']}")
        self._creds_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        for key in (
            "CW_KEY_ID",
            "CW_KEY_SECRET",
            "CW_SESSION_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_CONFIG_FILE",
        ):
            os.environ.pop(key, None)
        os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(self._creds_path)
        os.environ["AWS_PROFILE"] = "coreweave"
        try:
            import fsspec
            from rigging.filesystem.s3_compat import configure_coreweave_s3

            configure_coreweave_s3()
            fsspec.filesystem("s3").clear_instance_cache()
        except (ImportError, OSError, RuntimeError) as exc:
            log.debug("Ignoring CoreWeave S3 configure warning: %s", exc)

        exp_raw = str(payload.get("Expiration", "")).strip()
        try:
            dt = datetime.fromisoformat(exp_raw)
            self._expires_epoch = dt.astimezone(UTC).timestamp()
        except ValueError:
            self._expires_epoch = now + 3600.0
        log.info("Minted CoreWeave S3 credentials expiring at %s", exp_raw or "unknown")

    def close(self) -> None:
        if self._creds_path is not None and self._creds_path.exists():
            try:
                self._creds_path.unlink()
            except OSError:
                pass
            self._creds_path = None


class BusClient:
    """Single-writer-per-key JSON and file transport over local dir or S3 prefix."""

    def __init__(
        self,
        root: str,
        *,
        s3_session: CoreWeaveS3Session | None = None,
    ) -> None:
        self.root = root.rstrip("/")
        self._is_s3 = self.root.startswith("s3://")
        self._s3_session = s3_session
        if not self._is_s3:
            Path(self.root).mkdir(parents=True, exist_ok=True)

    def uri(self, rel_path: str) -> str:
        rel = rel_path.lstrip("/")
        return f"{self.root}/{rel}" if rel else self.root

    def _storage_path(self, rel_path: str) -> Any:
        if self._s3_session is not None:
            self._s3_session.ensure_credentials()
        from rigging.filesystem.storage_path import StoragePath

        return StoragePath(self.uri(rel_path))

    def _local_path(self, rel_path: str) -> Path:
        return Path(self.root) / rel_path.lstrip("/")

    def exists(self, rel_path: str) -> bool:
        if self._is_s3:
            return bool(self._storage_path(rel_path).exists())
        return self._local_path(rel_path).exists()

    def write_text(self, rel_path: str, text: str) -> None:
        if self._is_s3:
            self._storage_path(rel_path).write_text(text)
            return
        dst = self._local_path(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dst)

    def read_text(self, rel_path: str) -> str | None:
        if self._is_s3:
            sp = self._storage_path(rel_path)
            if not sp.exists():
                return None
            return str(sp.read_text())
        src = self._local_path(rel_path)
        if not src.is_file():
            return None
        return src.read_text(encoding="utf-8")

    def write_json(self, rel_path: str, payload: dict[str, Any]) -> None:
        self.write_text(rel_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def read_json(self, rel_path: str) -> dict[str, Any] | None:
        text = self.read_text(rel_path)
        if text is None:
            return None
        data = json.loads(text)
        if not isinstance(data, dict):
            raise TypeError(f"Expected JSON object at {self.uri(rel_path)}")
        return data

    def upload_file(self, local_src: Path, rel_path: str) -> None:
        if self._is_s3:
            sp = self._storage_path(rel_path)
            with local_src.open("rb") as src, sp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            return
        dst = self._local_path(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copyfile(local_src, tmp)
        os.replace(tmp, dst)

    def download_file(self, rel_path: str, local_dst: Path) -> bool:
        if self._is_s3:
            sp = self._storage_path(rel_path)
            if not sp.exists():
                return False
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            with sp.open("rb") as src, local_dst.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            return True
        src = self._local_path(rel_path)
        if not src.is_file():
            return False
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, local_dst)
        return True

    def list_json(self, subdir: str) -> list[str]:
        rel = subdir.strip("/")
        if self._is_s3:
            sp = self._storage_path(rel)
            if not sp.exists():
                return []
            out: list[str] = []
            for child in sp.ls():
                if child.name.endswith(".json"):
                    out.append(f"{rel}/{child.name}" if rel else child.name)
            return sorted(out)
        base = self._local_path(rel)
        if not base.is_dir():
            return []
        return sorted(
            f"{rel}/{p.name}" if rel else p.name
            for p in base.iterdir()
            if p.is_file() and p.name.endswith(".json")
        )
