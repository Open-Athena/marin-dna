"""Stage full pinned training shards on one worker, retaining their original row order."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from pathlib import Path
import argparse
import io
import json
import shutil
from urllib.request import urlopen

import fsspec
import msgspec
import zstandard


def stage(args):
    spec, shard, target = args
    filename = target / Path(shard["path"]).stem
    compressed = filename.with_suffix(".zst")
    for source in (spec["mirror"] + "/" + shard["path"],
                   f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{shard['path']}"):
        try:
            if source.startswith("s3://"):
                fsspec.filesystem("s3").get_file(source, str(compressed))
            else:
                with urlopen(source, timeout=120) as inp, compressed.open("wb") as out:
                    shutil.copyfileobj(inp, out, 1024 * 1024)
            with compressed.open("rb") as inp:
                if compressed.stat().st_size != shard["size"] or file_digest(inp, "sha256").hexdigest() != shard["sha256"]:
                    raise ValueError("Shard checksum mismatch")
            break
        except Exception:
            if source.startswith("https://"):
                raise
            print(f"Using pinned Hugging Face source for {shard['path']}", flush=True)
    with compressed.open("rb") as src, zstandard.ZstdDecompressor().stream_reader(src) as decoded:
        with io.BufferedReader(decoded, 1024 * 1024) as lines, filename.open("wb", buffering=1024 * 1024) as out:
            for line in lines:
                row = msgspec.json.decode(line)["seq"].encode("ascii")
                if len(row) != 255 or not row.isalpha():
                    raise ValueError(f"Unexpected sequence in {shard['path']}")
                out.write(row)
    compressed.unlink()
    print(f"Prepared {target.name}/{filename.name} ({filename.stat().st_size // 255:,} rows)", flush=True)
    return filename


def prepare(manifest, region, dest, workers):
    spec = manifest[region]
    dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        files = pool.map(stage, [(spec, shard, dest) for shard in spec["shards"]])
        with (dest / "sequences.partial").open("wb") as combined:
            for name in files:
                with name.open("rb") as src:
                    shutil.copyfileobj(src, combined, 8 * 1024 * 1024)
                name.unlink()
    (dest / "sequences.partial").rename(dest / "sequences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("regions", nargs="+", choices=["cds", "upstream"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    for region in args.regions:
        prepare(json.loads(args.manifest.read_text()), region, args.destination / region, args.workers)
