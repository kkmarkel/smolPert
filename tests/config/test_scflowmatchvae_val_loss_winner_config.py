from pathlib import Path

from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src/smolpert/configs"
WINNER = "sciplex3_chemcpa_ood_bench/scflowmatchvae/scflowmatchvae_val_loss_hpo_winner"


def test_scflowmatchvae_val_loss_winner_locks_run55_on_chemcpa_ood() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                f"experiment={WINNER}",
                "paths.data_dir=/tmp/data",
                "paths.log_dir=/tmp/logs",
            ],
        )

    assert config.model._target_ == "smolpert.modelcore.models.scFlowMatchVAE"
    assert config.data.splitter.cache_name == "chemcpa_ood"
    assert config.data.splitter.regenerate_on_mismatch is False
    assert config.data.transform.conf.perturbation_encoding == "molformer"
    assert config.seed == 42
    assert config.trainer.min_epochs == 5
    assert config.trainer.max_epochs == 500
    assert config.test is True
    assert config.validation_response_evaluation is False
    assert config.train_run_name == "id44_scflowmatchvae_molformer_chemcpa_ood_val_loss_winner"
    assert config.model.lambda_kl == 1.0
    assert config.model.lambda_flow == 1.0
    assert config.model.lr == 0.0004564758608243367
    assert config.model.wd == 4.121505665696229e-06
    assert config.model.latent_dim == 64
    assert config.model.flow_dropout == 0.2
    assert config.model.num_flow_steps == 16
    assert config.model.n_layers_pert_emb == 3
    assert config.model.n_hidden_pert_emb == 512
