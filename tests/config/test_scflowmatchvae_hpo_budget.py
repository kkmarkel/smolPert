"""The revised scFMVAE V1 search has60total trials and includes latent32."""
from pathlib import Path
import pytest
from hydra import compose, initialize_config_dir

CONFIG = Path(__file__).resolve().parents[2] / 'src/smolpert/configs'
PROFILES = [
    'scflowmatchvae_val_loss_search_weights_optuna',
    'scflowmatchvae_val_loss_fixed_weights_optuna',
    'scflowmatchvae_response_v1_val_loss_epoch_optuna',
    'scflowmatchvae_response_v1_response_v1_epoch_optuna',
]

@pytest.mark.parametrize('profile', PROFILES)
def test_revised_v1_hpo_budget_and_latent_domain(profile):
    with initialize_config_dir(config_dir=str(CONFIG), version_base='1.3'):
        cfg = compose(config_name='train', overrides=[
            'data=sciplex3_10umol_24h_hvg_clean', f'hpo={profile}',
        ], return_hydra_config=True)
    assert cfg.hydra.sweeper.n_trials == 60
    assert cfg.hydra.sweeper.params['model.latent_dim'] == 'choice(32, 64, 128, 192, 256, 512)'
    assert cfg.hydra.sweeper.n_jobs == cfg.hydra.launcher.n_jobs == 5
