"""Deterministic 110-genome roster, species_tax_id deduplication, and 5-fold CV assignment."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from marin_dna.evals.cds_ladder.schema import NUM_CV_FOLDS

CV_SPLIT_SEED = 2026
CARBON_A_BUCKET = "HuggingFaceBio/Carbon-A-training-data"
GENERTEAM_DATASET = "GenerTeam/cds-annotation"
GENERTEAM_REVISION = "fed49c0999f0f606b9367b0e5c021ff877925c95"
CARBON_A_MODEL_REVISION = "ee6359990109eef6adccfd19aba8ca64b48ae514"
GENERANNO_GIT_REVISION = "29a93db37ec8b9a44e41502de5dbb4e5cf630830"
EVO2_GIT_REVISION = "53f195997257c56c00e5ef8d33a54f5baad143a6"

# Duplicate Archaea present inside GenerTeam bacteria_annotation_summary.parquet.
GENERTEAM_BACTERIA_DUPLICATE_ARCHAEA: frozenset[str] = frozenset(
    {
        "Archaeoglobus_fulgidus",
        "Halobacterium_salinarum",
        "Aeropyrum_pernix",
        "Natronomonas_pharaonis",
    }
)


@dataclass(frozen=True)
class GenomeEntry:
    """One deduplicated species genome in the CDS eval ladder roster."""

    genome_id: str
    assembly: str
    species: str
    species_tax_id: int
    domain: str
    clade: str
    source_split: str
    pretrain_novelty: str
    codon_table: int
    cv_fold: int
    source_kind: str  # "carbon_a_bucket" | "ncbi_refseq" | "generteam_prok"
    bucket_prefix: str | None = None
    generteam_parquet: str | None = None
    generteam_base_name: str | None = None
    replicon_accessions: tuple[str, ...] = ()


# Complete 46 eukaryotic assemblies pinned directly from spec Dropdown 1.
# Note: Sus scrofa (tax_id=9823) appears in both eval/seen (GCF_000003025.6) and
# eval/unseen (GCF_054392235.1); deduplicate_and_assign_folds drops the unseen duplicate.
RAW_EUKARYOTIC_ASSEMBLIES: tuple[dict[str, Any], ...] = (
    # eval/seen (26)
    {
        "assembly": "GCF_000001405.40",
        "species": "Homo sapiens",
        "species_tax_id": 9606,
        "clade": "mammal",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000001405.40",
    },
    {
        "assembly": "GCF_000001635.27",
        "species": "Mus musculus",
        "species_tax_id": 10090,
        "clade": "mammal",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000001635.27",
    },
    {
        "assembly": "GCF_000003025.6",
        "species": "Sus scrofa",
        "species_tax_id": 9823,
        "clade": "mammal",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000003025.6",
    },
    {
        "assembly": "GCF_016699485.2",
        "species": "Gallus gallus",
        "species_tax_id": 9031,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_016699485.2",
    },
    {
        "assembly": "GCF_000004195.4",
        "species": "Xenopus tropicalis",
        "species_tax_id": 8364,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000004195.4",
    },
    {
        "assembly": "GCF_049306965.1",
        "species": "Danio rerio",
        "species_tax_id": 7955,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_049306965.1",
    },
    {
        "assembly": "GCF_000001215.4",
        "species": "Drosophila melanogaster",
        "species_tax_id": 7227,
        "clade": "invertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000001215.4",
    },
    {
        "assembly": "GCF_000002985.6",
        "species": "Caenorhabditis elegans",
        "species_tax_id": 6239,
        "clade": "invertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002985.6",
    },
    {
        "assembly": "GCF_000002235.5",
        "species": "Strongylocentrotus purpuratus",
        "species_tax_id": 7668,
        "clade": "invertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002235.5",
    },
    {
        "assembly": "GCF_000327385.1",
        "species": "Lottia gigantea",
        "species_tax_id": 225164,
        "clade": "invertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000327385.1",
    },
    {
        "assembly": "GCF_932526225.1",
        "species": "Nematostella vectensis",
        "species_tax_id": 45351,
        "clade": "invertebrate",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_932526225.1",
    },
    {
        "assembly": "GCF_000001735.4",
        "species": "Arabidopsis thaliana",
        "species_tax_id": 3702,
        "clade": "plant",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000001735.4",
    },
    {
        "assembly": "GCF_034140825.1",
        "species": "Oryza sativa",
        "species_tax_id": 4530,
        "clade": "plant",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_034140825.1",
    },
    {
        "assembly": "GCF_000002775.5",
        "species": "Populus trichocarpa",
        "species_tax_id": 3694,
        "clade": "plant",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002775.5",
    },
    {
        "assembly": "GCF_000002425.5",
        "species": "Physcomitrium patens",
        "species_tax_id": 3218,
        "clade": "plant",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002425.5",
    },
    {
        "assembly": "GCF_000002595.2",
        "species": "Chlamydomonas reinhardtii",
        "species_tax_id": 3055,
        "clade": "plant",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002595.2",
    },
    {
        "assembly": "GCF_000146045.2",
        "species": "Saccharomyces cerevisiae",
        "species_tax_id": 4932,
        "clade": "fungi",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000146045.2",
    },
    {
        "assembly": "GCF_000002945.2",
        "species": "Schizosaccharomyces pombe",
        "species_tax_id": 4896,
        "clade": "fungi",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002945.2",
    },
    {
        "assembly": "GCF_000182925.2",
        "species": "Neurospora crassa",
        "species_tax_id": 5141,
        "clade": "fungi",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000182925.2",
    },
    {
        "assembly": "GCF_000182895.1",
        "species": "Coprinopsis cinerea",
        "species_tax_id": 5346,
        "clade": "fungi",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000182895.1",
    },
    {
        "assembly": "GCF_026210795.1",
        "species": "Rhizophagus irregularis",
        "species_tax_id": 588596,
        "clade": "fungi",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_026210795.1",
    },
    {
        "assembly": "GCF_000002765.6",
        "species": "Plasmodium falciparum",
        "species_tax_id": 5833,
        "clade": "protozoa",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002765.6",
    },
    {
        "assembly": "GCF_000002445.2",
        "species": "Trypanosoma brucei",
        "species_tax_id": 5691,
        "clade": "protozoa",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002445.2",
    },
    {
        "assembly": "GCF_000004695.1",
        "species": "Dictyostelium discoideum",
        "species_tax_id": 44689,
        "clade": "protozoa",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000004695.1",
    },
    {
        "assembly": "GCF_000002435.2",
        "species": "Giardia duodenalis",
        "species_tax_id": 5741,
        "clade": "protozoa",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_000002435.2",
    },
    {
        "assembly": "GCF_008403515.1",
        "species": "Naegleria fowleri",
        "species_tax_id": 5763,
        "clade": "protozoa",
        "source_split": "carbon_a_seen",
        "bucket_prefix": "eval/seen/GCF_008403515.1",
    },
    # eval/unseen (14 assemblies; 13 new species after deduplicating Sus scrofa)
    {
        "assembly": "GCF_054371585.1",
        "species": "Giraffa tippelskirchi",
        "species_tax_id": 439328,
        "clade": "mammal",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_054371585.1",
    },
    {
        "assembly": "GCF_055505025.1",
        "species": "Bos grunniens",
        "species_tax_id": 30521,
        "clade": "mammal",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_055505025.1",
    },
    {
        "assembly": "GCF_055000105.1",
        "species": "Myodes glareolus",
        "species_tax_id": 447135,
        "clade": "mammal",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_055000105.1",
    },
    {
        "assembly": "GCF_054392235.1",
        "species": "Sus scrofa",
        "species_tax_id": 9823,
        "clade": "mammal",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_054392235.1",
    },
    {
        "assembly": "GCF_054491055.1",
        "species": "Hypomesus nipponensis",
        "species_tax_id": 240826,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_054491055.1",
    },
    {
        "assembly": "GCF_057233095.1",
        "species": "Heloderma suspectum",
        "species_tax_id": 8551,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_057233095.1",
    },
    {
        "assembly": "GCF_905368555.1",
        "species": "Meleagris gallopavo",
        "species_tax_id": 9103,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_905368555.1",
    },
    {
        "assembly": "GCF_056783735.1",
        "species": "Eptatretus burgeri",
        "species_tax_id": 7764,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_056783735.1",
    },
    {
        "assembly": "GCF_055691185.1",
        "species": "Crinia signifera",
        "species_tax_id": 8373,
        "clade": "other_vertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_055691185.1",
    },
    {
        "assembly": "GCF_016097725.1",
        "species": "Ips typographus",
        "species_tax_id": 46582,
        "clade": "invertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_016097725.1",
    },
    {
        "assembly": "GCF_056956725.1",
        "species": "Heliconius melpomene",
        "species_tax_id": 34740,
        "clade": "invertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_056956725.1",
    },
    {
        "assembly": "GCF_055883805.1",
        "species": "Amblyomma maculatum",
        "species_tax_id": 34609,
        "clade": "invertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_055883805.1",
    },
    {
        "assembly": "GCF_963924565.1",
        "species": "Ascidiella aspersa",
        "species_tax_id": 7725,
        "clade": "invertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_963924565.1",
    },
    {
        "assembly": "GCF_978046115.1",
        "species": "Saccoglossus kowalevskii",
        "species_tax_id": 10224,
        "clade": "invertebrate",
        "source_split": "carbon_a_unseen",
        "bucket_prefix": "eval/unseen/GCF_978046115.1",
    },
    # eval/nonstandard_code (1)
    {
        "assembly": "GCF_000189635.1",
        "species": "Tetrahymena thermophila",
        "species_tax_id": 5911,
        "clade": "protozoa",
        "source_split": "carbon_a_nonstandard",
        "bucket_prefix": "eval/nonstandard_code/GCF_000189635.1",
        "codon_table": 6,
    },
    # Evo 2 A.3.9 extra plants (5, P2 test-only)
    {
        "assembly": "GCF_904849725.1",
        "species": "Hordeum vulgare",
        "species_tax_id": 4513,
        "clade": "plant",
        "source_split": "evo2_a39_extra",
    },
    {
        "assembly": "GCF_020520425.1",
        "species": "Spinacia oleracea",
        "species_tax_id": 3562,
        "clade": "plant",
        "source_split": "evo2_a39_extra",
    },
    {
        "assembly": "GCF_030704535.1",
        "species": "Vitis vinifera",
        "species_tax_id": 29760,
        "clade": "plant",
        "source_split": "evo2_a39_extra",
    },
    {
        "assembly": "GCF_000208745.1",
        "species": "Theobroma cacao",
        "species_tax_id": 3641,
        "clade": "plant",
        "source_split": "evo2_a39_extra",
    },
    {
        "assembly": "GCF_000143415.4",
        "species": "Selaginella moellendorffii",
        "species_tax_id": 88036,
        "clade": "plant",
        "source_split": "evo2_a39_extra",
    },
)


def _ncbi_species_tax_id_from_nuccore(accession: str, session: requests.Session) -> tuple[int, str]:
    """Resolve a RefSeq replicon accession to its species-level NCBI tax_id and scientific name."""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    r = session.get(
        url,
        params={"db": "nuccore", "id": accession, "retmode": "json"},
        timeout=30,
    )
    r.raise_for_status()
    payload = r.json()
    uids = payload.get("result", {}).get("uids", [])
    if not uids:
        raise ValueError(f"NCBI esummary returned no UID for {accession}")
    rec = payload["result"][uids[0]]
    raw_tax_id = int(rec["taxid"])
    # Resolve strain tax_id -> species-level tax_id via NCBI Datasets Taxonomy v2.
    tax_url = f"https://api.ncbi.nlm.nih.gov/datasets/v2/taxonomy/taxon/{raw_tax_id}/dataset_report"
    tr = session.get(tax_url, timeout=30)
    tr.raise_for_status()
    reports = tr.json().get("reports", [])
    if not reports:
        return raw_tax_id, str(rec.get("organism", accession))
    tax = reports[0].get("taxonomy", {})
    cls = tax.get("classification", {})
    species_node = cls.get("species", {})
    sp_tax_id = int(species_node.get("id", raw_tax_id))
    sp_name = str(
        species_node.get("name", tax.get("organism_name", rec.get("organism", accession)))
    )
    return sp_tax_id, sp_name


def discover_generteam_prokaryotes() -> list[dict[str, Any]]:
    """Read lightweight metadata columns from GenerTeam/cds-annotation and group by species."""
    import huggingface_hub as hh
    import pyarrow.parquet as pq

    fs = hh.HfFileSystem()
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for domain, fname in (
        ("archaea", "archaea_annotation_summary.parquet"),
        ("bacteria", "bacteria_annotation_summary.parquet"),
    ):
        with fs.open(f"datasets/{GENERTEAM_DATASET}@{GENERTEAM_REVISION}/{fname}", "rb") as fh:
            tbl = pq.read_table(fh, columns=["species_name", "description", "type"])
        for sp_row, desc, rtype in zip(
            tbl["species_name"].to_pylist(),
            tbl["description"].to_pylist(),
            tbl["type"].to_pylist(),
            strict=True,
        ):
            base_name = str(sp_row).rsplit("_", 2)[0]
            if domain == "bacteria" and base_name in GENERTEAM_BACTERIA_DUPLICATE_ARCHAEA:
                continue
            acc = str(desc).split()[0]
            key = (domain, base_name)
            entry = grouped.setdefault(
                key,
                {
                    "domain": domain,
                    "clade": domain,
                    "generteam_parquet": fname,
                    "generteam_base_name": base_name,
                    "genome_acc": None,
                    "replicon_accessions": [],
                },
            )
            entry["replicon_accessions"].append(acc)
            if rtype == "genome" and entry["genome_acc"] is None:
                entry["genome_acc"] = acc

    session = requests.Session()
    resolved: list[dict[str, Any]] = []
    for (_dom, base_name), info in sorted(grouped.items()):
        primary_acc = info["genome_acc"] or info["replicon_accessions"][0]
        sp_tax_id, sp_name = _ncbi_species_tax_id_from_nuccore(primary_acc, session)
        resolved.append(
            {
                "assembly": primary_acc,
                "species": sp_name,
                "species_tax_id": sp_tax_id,
                "domain": info["domain"],
                "clade": info["clade"],
                "source_split": "generanno_prok",
                "codon_table": 11,
                "source_kind": "generteam_prok",
                "generteam_parquet": info["generteam_parquet"],
                "generteam_base_name": base_name,
                "replicon_accessions": tuple(info["replicon_accessions"]),
            }
        )
        time.sleep(0.12)  # Stay well below NCBI anonymous rate limit (3 req/s).
    return resolved


def deduplicate_and_assign_folds(
    raw_eukaryotes: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    raw_prokaryotes: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    seed: int = CV_SPLIT_SEED,
) -> tuple[list[GenomeEntry], list[dict[str, Any]]]:
    """Deduplicate by species_tax_id (retaining eval/seen) and assign 5-fold species CV."""
    # Priority order ensures eval/seen wins over eval/unseen (e.g. Sus scrofa tax_id=9823).
    split_priority = {
        "carbon_a_seen": 0,
        "carbon_a_nonstandard": 1,
        "generanno_prok": 2,
        "carbon_a_unseen": 3,
        "evo2_a39_extra": 4,
    }
    combined: list[dict[str, Any]] = []
    for row in raw_eukaryotes:
        r = dict(row)
        r.setdefault("domain", "eukaryota")
        r.setdefault("codon_table", 1)
        r.setdefault(
            "source_kind",
            "ncbi_refseq" if r["source_split"] == "evo2_a39_extra" else "carbon_a_bucket",
        )
        r.setdefault("replicon_accessions", ())
        combined.append(r)
    for row in raw_prokaryotes:
        combined.append(dict(row))

    combined.sort(
        key=lambda r: (
            split_priority.get(r["source_split"], 99),
            r["species_tax_id"],
            r["assembly"],
        )
    )

    kept_by_tax: dict[int, dict[str, Any]] = {}
    dropped_duplicates: list[dict[str, Any]] = []
    for row in combined:
        tid = int(row["species_tax_id"])
        if tid in kept_by_tax:
            dropped_duplicates.append(
                {
                    "dropped_assembly": row["assembly"],
                    "dropped_split": row["source_split"],
                    "species": row["species"],
                    "species_tax_id": tid,
                    "retained_assembly": kept_by_tax[tid]["assembly"],
                    "retained_split": kept_by_tax[tid]["source_split"],
                }
            )
            continue
        kept_by_tax[tid] = row

    # Assign outer folds 0..4 round-robin after seeded permutation within (clade, source_split).
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    test_only: list[dict[str, Any]] = []
    for row in kept_by_tax.values():
        if row["source_split"] in ("carbon_a_nonstandard", "evo2_a39_extra"):
            test_only.append(row)
        else:
            strata.setdefault((row["clade"], row["source_split"]), []).append(row)

    entries: list[GenomeEntry] = []
    clade_fold_offset: dict[str, int] = {}
    for clade, split_name in sorted(strata.keys()):
        group = sorted(strata[(clade, split_name)], key=lambda r: int(r["species_tax_id"]))
        perm = rng.permutation(len(group)).tolist()
        base_offset = clade_fold_offset.get(clade, 0)
        for idx, pos_in_group in enumerate(perm):
            row = group[pos_in_group]
            fold = (base_offset + idx) % NUM_CV_FOLDS
            entries.append(_row_to_entry(row, cv_fold=fold))
        clade_fold_offset[clade] = (base_offset + len(group)) % NUM_CV_FOLDS

    for row in sorted(test_only, key=lambda r: (r["source_split"], int(r["species_tax_id"]))):
        entries.append(_row_to_entry(row, cv_fold=-1))

    entries.sort(key=lambda e: (e.domain, e.clade, e.source_split, e.species_tax_id))
    return entries, dropped_duplicates


def _row_to_entry(row: dict[str, Any], *, cv_fold: int) -> GenomeEntry:
    split_name = str(row["source_split"])
    novelty = "post_og2_2026" if split_name == "carbon_a_unseen" else "seen_in_og2"
    assembly = str(row["assembly"])
    return GenomeEntry(
        genome_id=assembly,
        assembly=assembly,
        species=str(row["species"]),
        species_tax_id=int(row["species_tax_id"]),
        domain=str(row["domain"]),
        clade=str(row["clade"]),
        source_split=split_name,
        pretrain_novelty=novelty,
        codon_table=int(row.get("codon_table", 1)),
        cv_fold=int(cv_fold),
        source_kind=str(row["source_kind"]),
        bucket_prefix=row.get("bucket_prefix"),
        generteam_parquet=row.get("generteam_parquet"),
        generteam_base_name=row.get("generteam_base_name"),
        replicon_accessions=tuple(row.get("replicon_accessions", ())),
    )


def save_roster_json(
    entries: list[GenomeEntry],
    dropped_duplicates: list[dict[str, Any]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cv_split_seed": CV_SPLIT_SEED,
        "num_genomes": len(entries),
        "dropped_duplicates": dropped_duplicates,
        "genomes": [asdict(e) for e in entries],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_roster_json(path: Path) -> list[GenomeEntry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[GenomeEntry] = []
    for row in raw["genomes"]:
        row = dict(row)
        row["replicon_accessions"] = tuple(row.get("replicon_accessions", ()))
        out.append(GenomeEntry(**row))
    return out
