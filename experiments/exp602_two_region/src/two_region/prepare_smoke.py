"""Build small Levanter DNA caches from the pinned first shard of each arm."""
import argparse
import json
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import zstandard
from levanter.store.cache import CacheMetadata, SerialCacheWriter
from levanter.tokenizers import load_tokenizer

from .experiment import DATA, TOKENIZER, reference


def prepare(target: Path) -> None:
    processor = reference.TRAIN_FORMAT.build_preprocessor(load_tokenizer(TOKENIZER))
    for region, (release, revision, _) in DATA.items():
        dataset = f"marin-dna/genomes-v5-genome_set-animals-intervals-{release}_255_128"
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/data/train/shard_0000.jsonl.zst"
        dest = target / region / "train"
        with urlopen(url, timeout=120) as response, zstandard.open(response, "rt") as lines:
            with SerialCacheWriter(str(dest), processor.output_exemplar, metadata=CacheMetadata(processor.metadata)) as writer:
                for _ in range(96):
                    rows = [json.loads(line) for line in islice(lines, 1024)]
                    if len(rows) != 1024 or any(len(r["seq"]) != 255 for r in rows):
                        raise ValueError(f"Unexpected {region} input")
                    writer.write_batch(processor(rows))
        print(f"Prepared 98,304 {region} examples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    prepare(parser.parse_args().target)
