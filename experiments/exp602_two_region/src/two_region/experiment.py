"""Four fixed-budget upstream and coding training runs for paper issue 24."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import os

import jmp
from experiments.defaults import default_tokenize
from experiments.dna import exp135_bolinas_mix_sweep as reference
from fray.cluster import ResourceConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.main.train_lm import TrainLmConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.executor import Executor, ExecutorStep, this_output_path
from marin.execution.remote import remote
from marin.processing.tokenize import lm_mixture_data_config
from marin.training.training import TrainLmOnPodConfig, run_levanter_train_lm

TOKENIZER = "experiments/two_region/tokenizer"
DATA = {
    "upstream": ("v1", "5acb6fef8a444609896724c9c28f0ec1eea503ef", 68_286_166),
    "cds": ("v5", "be993cd299dae650d6426d07d743404fdafba156", 242_334_716),
}
TOTAL = sum(source[2] for source in DATA.values())
ARMS = {
    "upstream_only": {"upstream": 1.0},
    "cds_only": {"cds": 1.0},
    "balanced": {"upstream": 0.5, "cds": 0.5},
    "proportional": {k: source[2] / TOTAL for k, source in DATA.items()},
}
UPDATES = (1000, 3000, 5000, 7000, 9000, 11000)
TOKENS = UPDATES[-1] * reference.BATCH_SIZE * 256


def input_step(region: str, smoke: bool) -> ExecutorStep:
    release, revision, _ = DATA[region]
    repo = f"marin-dna/genomes-v5-genome_set-animals-intervals-{release}_255_128"
    shard = "shard_0000" if smoke else "shard_*"
    step = default_tokenize(
        name=f"exp602-{region}-{revision}-{shard.rstrip('*')}-v1",
        dataset=f"hf://datasets/{repo}@{revision}/data/train/{shard}.jsonl.zst",
        tokenizer=TOKENIZER,
        format=reference.TRAIN_FORMAT,
    )
    return replace(step, config=replace(step.config, max_workers=2 if smoke else 32))


def train_on_worker(config: TrainLmOnPodConfig) -> None:
    secret = Path(
        os.environ.get("RIGGING_SECRETS_DIR", "/run/rigging/secrets"), "WANDB_API_KEY"
    )
    if secret.is_file():
        os.environ["WANDB_API_KEY"] = secret.read_text().strip()
    run_levanter_train_lm(config)


def training(arm: str, smoke: bool, project: str) -> ExecutorStep:
    if not Path(TOKENIZER, "tokenizer.json").is_file():
        raise FileNotFoundError(
            "Prepare the pinned Marin runtime and run from its root"
        )
    weights = ARMS[arm]
    updates = (10, 20) if smoke else UPDATES
    name = f"dna-exp602-{arm}-{'smoke' if smoke else 'full'}-v1"
    data = lm_mixture_data_config({k: input_step(k, smoke) for k in weights}, weights)
    heuristic = reference.DNA_SCALING_HEURISTIC
    model = replace(
        heuristic._build_model_config(reference.MODEL_HIDDEN_SIZE, 256),
        initializer_range=reference.REFERENCE_HPARAMS.initializer_range,
        tokenizer=TOKENIZER,
    )
    labels = tuple(step - 1 for step in updates)
    trainer = TrainerConfig(
        id=name,
        seed=0,
        tracker=WandbConfig(project=project, name=name, group="dna-exp602"),
        mp=jmp.get_policy("p=f32,c=bfloat16"),
        train_batch_size=reference.BATCH_SIZE,
        num_train_steps=updates[-1],
        per_device_parallelism=reference.PER_DEVICE_PARALLELISM,
        mesh=MeshConfig(axes={"replica": 1, "data": -1, "model": 1}),
        allow_nondivisible_batch_size=True,
        checkpointer=CheckpointerConfig(
            keep=[{"every": n, "until": n} for n in labels[:-1]]
            + [{"every": labels[-1], "until": None}]
        ),
    )
    config = TrainLmConfig(
        data=data,
        model=model,
        trainer=trainer,
        train_seq_len=256,
        data_seed=0,
        z_loss_weight=reference.REFERENCE_HPARAMS.z_loss_weight,
        optimizer=heuristic.build_optimizer_config(reference.BATCH_SIZE, TOKENS),
        initialize_from_hf=False,
        hf_export_labels=labels,
    )
    resources = ResourceConfig.with_tpu("v5p-8", ram="128g", regions=["us-east5"])
    return ExecutorStep(
        name=f"checkpoints/{name}",
        fn=remote(
            train_on_worker,
            resources=resources,
            pip_dependency_groups=["tpu"],
            env_vars={"WANDB_ENTITY": os.environ["WANDB_ENTITY"]}
            if "WANDB_ENTITY" in os.environ
            else {},
        ),
        config=TrainLmOnPodConfig(
            train_config=config, resources=resources, output_path=this_output_path()
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--mode", choices=("smoke", "production"), required=True)
    parser.add_argument("--project", required=True, help="W&B project")
    parser.add_argument(
        "--prefix", required=True, help="Regional GCS experiment prefix"
    )
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    step = training(args.arm, args.mode == "smoke", args.project)
    config = step.config.train_config
    print(
        step.name,
        config.data.train_weights,
        config.trainer.num_train_steps,
        config.hf_export_labels,
        config.optimizer,
        flush=True,
    )
    if args.run:
        if not args.prefix.startswith("gs://marin-us-east5/"):
            parser.error("Use a prefix in the training worker's regional bucket")
        secret = Path(
            os.environ.get("RIGGING_SECRETS_DIR", "/run/rigging/secrets"),
            "WANDB_API_KEY",
        )
        if not os.getenv("WANDB_ENTITY") or not (
            secret.is_file() or os.getenv("WANDB_API_KEY")
        ):
            parser.error("The coordinator needs WANDB_ENTITY and WANDB_API_KEY")
    Executor(
        prefix=args.prefix, executor_info_base_path=args.prefix + "/experiments"
    ).run([step], dry_run=not args.run)


if __name__ == "__main__":
    main()
