from experiments.two_region.experiment import ARMS, TOKENS, training


def test_production_configs():
    configs = [training(arm, False, "test").config.train_config for arm in ARMS]
    for arm, cfg in zip(ARMS, configs, strict=True):
        assert cfg.data.train_weights == ARMS[arm]
        assert cfg.data.max_train_batches is None
        assert (
            cfg.trainer.num_train_steps
            * cfg.trainer.train_batch_size
            * cfg.train_seq_len
            == TOKENS
            == 23068672000
        )
        assert cfg.trainer.seed == cfg.data_seed == 0
        assert cfg.initialize_from_hf is False and cfg.trainer.initialize_from is None
        assert cfg.optimizer == configs[0].optimizer and cfg.model == configs[0].model
        assert cfg.hf_export_labels == (999, 2999, 4999, 6999, 8999, 10999)
    assert len({cfg.trainer.id for cfg in configs}) == 4


def test_smoke_has_distinct_inputs_and_resume_path():
    smoke = training("balanced", True, "test").config.train_config
    production = training("balanced", False, "test").config.train_config
    assert smoke.trainer.num_train_steps == 20
    assert smoke.hf_export_labels == (9, 19)
    assert smoke.trainer.id != production.trainer.id
    assert smoke.optimizer == production.optimizer
    for component in smoke.data.components.values():
        assert "shard_0000" in component.cache_dir.step.config.train_paths[0]


def test_h100_smoke_retains_the_balanced_training_recipe(tmp_path):
    from experiments.two_region.h100_smoke import smoke_config
    from levanter.tracker.json_logger import JsonLoggerConfig

    source = training("balanced", True, "test").config.train_config
    gpu = smoke_config(tmp_path / "data", tmp_path / "output")
    assert gpu.data.train_weights == {"cds": 0.5, "upstream": 0.5}
    assert gpu.optimizer == source.optimizer and gpu.model == source.model
    assert gpu.trainer.train_batch_size == 8192 and gpu.trainer.per_device_parallelism == 32
    assert isinstance(gpu.trainer.tracker, JsonLoggerConfig)
    assert not gpu.trainer.distributed.initialize_jax_distributed
    assert gpu.trainer.num_train_steps == 20 and gpu.hf_export_labels == (9, 19)
    restore = smoke_config(tmp_path / "data", tmp_path / "output", restore=True)
    assert restore.trainer.load_checkpoint
    assert restore.trainer.load_checkpoint_path == str(tmp_path / "output/native/step-19")
    assert restore.hf_save_path is None
