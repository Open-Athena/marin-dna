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
            raise SsoExpiredError(
                f"iris auth cw-s3-creds failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )

        payload = json.loads(proc.stdout)
        access_key = payload["AccessKeyId"]
        secret_key = payload["SecretAccessKey"]
        session_token = payload.get("SessionToken", "")
        exp_raw = payload.get("Expiration", "")
        if exp_raw:
            exp_dt = datetime.fromisoformat(exp_raw)
            self._expires_epoch = exp_dt.astimezone(UTC).timestamp()
        else:
            self._expires_epoch = now + 3600.0

        if self._creds_path is None:
            fd, tmp = tempfile.mkstemp(prefix="marin-cw-exp653-", suffix=".ini")
            os.close(fd)
            os.chmod(tmp, 0o600)
            self._creds_path = Path(tmp)

        lines = [
            "[coreweave]",
            f"aws_access_key_id={access_key}",
            f"aws_secret_access_key={secret_key}",
        ]
        if session_token:
            lines.append(f"aws_session_token={session_token}")
        tmp_write = self._creds_path.with_suffix(".tmp")
        tmp_write.unlink(missing_ok=True)
        fd_w = os.open(tmp_write, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd_w, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp_write, self._creds_path)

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

    def close(self) -> None:
        if self._creds_path is not None:
            try:
                self._creds_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._creds_path = None


class BusClient:
    """Single-writer-per-key artifact store backed by S3 (StoragePath) or a local directory."""

    def __init__(self, root: str, *, s3_session: CoreWeaveS3Session | None = None) -> None:
        self.root = root.rstrip("/")
        self._is_s3 = self.root.startswith("s3://")
        self._s3_session = s3_session if self._is_s3 else None
        if not self._is_s3:
            Path(self.root).mkdir(parents=True, exist_ok=True)

    def _uri(self, rel: str) -> str:
        clean = rel.lstrip("/")
        return f"{self.root}/{clean}"

    def _ensure_auth(self) -> None:
        if self._s3_session is not None:
            self._s3_session.ensure_credentials()

    def exists(self, rel: str) -> bool:
        if not self._is_s3:
            return Path(self._uri(rel)).exists()
        self._ensure_auth()
        from rigging.filesystem.storage_path import StoragePath

        return bool(StoragePath(self._uri(rel)).exists())

    def write_text(self, rel: str, text: str) -> str:
        uri = self._uri(rel)
        if not self._is_s3:
            dst = Path(uri)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, dst)
            return uri
        self._ensure_auth()
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(uri).write_text(text)
        return uri

    def read_text(self, rel: str) -> str | None:
        uri = self._uri(rel)
        if not self._is_s3:
            src = Path(uri)
            return src.read_text(encoding="utf-8") if src.is_file() else None
        self._ensure_auth()
        from rigging.filesystem.storage_path import StoragePath

        sp = StoragePath(uri)
        if not sp.exists():
            return None
        return str(sp.read_text())

    def write_json(self, rel: str, payload: dict[str, Any]) -> str:
        return self.write_text(
            rel,
            json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n",
        )

    def read_json(self, rel: str) -> dict[str, Any] | None:
        raw = self.read_text(rel)
        if raw is None:
            return None
        return dict(json.loads(raw))

    def upload_file(self, local_path: Path, rel: str) -> str:
        uri = self._uri(rel)
        if not self._is_s3:
            dst = Path(uri)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, dst)
            return uri
        self._ensure_auth()
        from rigging.filesystem.storage_path import StoragePath

        with local_path.open("rb") as src_fh, StoragePath(uri).open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=8 * 1024 * 1024)
        return uri

    def download_file(self, rel: str, dst_path: Path) -> bool:
        uri = self._uri(rel)
        if not self._is_s3:
            src = Path(uri)
            if not src.is_file():
                return False
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_path)
            return True
        self._ensure_auth()
        from rigging.filesystem.storage_path import StoragePath

        sp = StoragePath(uri)
        if not sp.exists():
            return False
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("rb") as src_fh, dst_path.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=8 * 1024 * 1024)
        return True

    def list_files(self, subdir: str) -> list[str]:
        clean = subdir.strip("/")
        if not self._is_s3:
            base = Path(self._uri(clean))
            if not base.exists():
                return []
            return sorted(
                str(p.relative_to(Path(self.root))) for p in base.rglob("*") if p.is_file()
            )
        self._ensure_auth()
        from rigging.filesystem.storage_path import StoragePath

        prefix_uri = self._uri(clean)
        pattern_sp = StoragePath(f"{prefix_uri}/**/*")
        root_prefix = self.root.rstrip("/") + "/"
        raw_paths: list[str] = []
        for item in pattern_sp.glob():
            s = str(item)
            if s.endswith("/"):
                continue
            if s.startswith(root_prefix):
                raw_paths.append(s[len(root_prefix) :])
        # Filter out synthetic S3 directory prefixes that are strict prefixes of child objects.
        out = [
            p
            for p in raw_paths
            if not any(other.startswith(f"{p}/") for other in raw_paths)
        ]
        return sorted(out)
