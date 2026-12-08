"""New HPO defaults use five process-isolated trials; ordinary fits stay serial."""
from pathlib import Path
import tomllib

import pytest
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / 'src/smolpert/configs'
PROFILES = sorted(p.stem for p in (CONFIG_DIR / 'hpo').glob('*_optuna.yaml'))


@pytest.mark.parametrize('profile', PROFILES)
def test_new_hpo_uses_five_loky_processes(profile):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base='1.3'):
        cfg = compose(config_name='train', overrides=[
            'data=sciplex3_10umol_24h_hvg_clean', f'hpo={profile}'
        ], return_hydra_config=True)
    assert cfg.hydra.sweeper.n_jobs == 5
    assert cfg.hydra.launcher._target_ == 'hydra_plugins.hydra_joblib_launcher.joblib_launcher.JoblibLauncher'
    assert cfg.hydra.launcher.n_jobs == 5
    assert cfg.hydra.launcher.backend == 'loky'
    assert int(cfg.hydra.launcher.batch_size) == 1
    assert int(cfg.hydra.launcher.pre_dispatch) == 5


def test_plain_training_keeps_basic_launcher():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base='1.3'):
        cfg = compose(config_name='train', overrides=[
            'data=sciplex3_10umol_24h_hvg_clean'
        ], return_hydra_config=True)
    assert cfg.hydra.launcher._target_.endswith('BasicLauncher')


def test_explicit_serial_hpo_override():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base='1.3'):
        cfg = compose(config_name='train', overrides=[
            'data=sciplex3_10umol_24h_hvg_clean',
            'hpo=scflowmatchvae_response_v1_val_loss_epoch_optuna',
            'hydra/launcher=basic', 'hydra.sweeper.n_jobs=1',
        ], return_hydra_config=True)
    assert cfg.hydra.launcher._target_.endswith('BasicLauncher')
    assert set(cfg.hydra.launcher) == {'_target_'}
    assert cfg.hydra.sweeper.n_jobs == 1


def test_hpo_extra_installs_process_launcher():
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    assert 'hydra-joblib-launcher==1.2.0' in data['project']['optional-dependencies']['hpo']
