# List of Model Parameters
This file lists all the parameters for the models in the smolPert library.

## Common Parameters

These parameters are inherited from the `PerturbationModel` base class. Individual model constructors expose different subsets; check the model-specific table before overriding a parameter.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `lr` | `float` | varies | Learning rate. |
| `wd` | `float` | varies | Weight decay. |
| `lr_scheduler_freq` | `int` | `1` | LR scheduler check frequency. | 
| `lr_scheduler_interval` | `str` | `"epoch"` | `"epoch"` or `"step"`. |
| `lr_scheduler_patience` | `int` | `15` | Epochs before LR reduction. |
| `lr_scheduler_factor` | `float` | `0.2` | LR reduction multiplier. |
| `output_space` | `Literal["genes", "embeddings"]` | `"genes"` | Output space. `"genes"`: decode to gene expression; `"embeddings"`: decode to embedding space. |
| `n_perts` | `int` | `None` | Number of perturbations in the dataset. If None, inferred from the datamodule. |

## scDiffVAEV2

`scDiffVAEV1` is the earlier diffusion-refinement model; `scDiffVAEV2` is the current paired conditional latent-diffusion model.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `latent_dim` | `int` | `128` | Latent dimension for the basal cell state, projected perturbation conditioning, and diffusion latent state. |
| `hidden_dims_enc` | `list[int]` | `[1024, 512]` | Encoder MLP hidden dimensions. |
| `hidden_dims_dec` | `list[int]` | `[512, 1024]` | Decoder MLP hidden dimensions. |
| `n_layers_pert_emb` | `int` | `2` | Number of layers in the perturbation embedding projection network. |
| `n_hidden_pert_emb` | `int` | `128` | Hidden width of the perturbation embedding projection network. |
| `reconstruction_loss` | `Literal["auto", "mse", "NB", "ZINB", "gaussian"]` | `"gaussian"` | Reconstruction objective. `"auto"` resolves to `"gaussian"`; use NB/ZINB only when raw-count/library-size semantics are intentional. |
| `encoder` | `Literal["deterministic", "VAE"]` | `"VAE"` | Encoder mode. `"VAE"` reparameterizes control and target latents during training and includes KL loss; evaluation uses their means. |
| `lambda_kl` | `float` | `1.0` | Weight applied to the KL term when `encoder="VAE"`. |
| `lambda_diff` | `float` | `1.0` | Weight applied to the diffusion training loss when diffusion is enabled. |
| `library_size_mode` | `Literal["observed", "learned"]` | `"observed"` | Source of library size for count likelihoods. Observed sums are used when available; learned fallback is used otherwise. |
| `use_attention` | `bool` | `true` | Enables cross-attention between basal latent state and projected perturbation embedding before diffusion/decoding. |
| `attention_embed_dim` | `int` | `128` | Token embedding width used by the attention block. Should be divisible by `num_heads`. |
| `num_heads` | `int` | `4` | Number of attention heads for cross-attention and transformer diffusion mode. |
| `latent_combination` | `Literal["additive_sum", "film"]` | `"additive_sum"` | Non-attention latent conditioning strategy used when `use_attention=false`. |
| `diffusion_enabled` | `bool` | `true` | Enables conditioned latent reverse diffusion and diffusion training loss. |
| `num_diffusion_steps` | `int` | `100` | Number of normalized-cosine diffusion timesteps used for training and reverse sampling. Must be positive. |
| `diffusion_dropout` | `float` | `0.1` | Dropout used in the diffusion predictor and related decoder/projection paths. |
| `diffusion_loss` | `Literal["epsilon", "v"]` | `"epsilon"` | Diffusion target parameterization: noise prediction (`"epsilon"`) or velocity prediction (`"v"`). |
| `diffusion_model` | `Literal["mlp", "transformer"]` | `"mlp"` | Architecture used for the conditioned diffusion predictor. |

## CPA

| Parameter | Type | Default | Description |
|---|---|---|---|
| `latent_dim` | `int` | `128` | Latent dimension for drug embeddings and VAE. |
| `hidden_dim` | `int` | `256` | Hidden dimension for encoder/decoder. |
| `n_layers_encoder` | `int` | `3` | Number of encoder layers. |
| `n_layers_decoder` | `int` | `3` | Number of decoder layers. |
| `n_hidden_pert_emb` | `int` | `128` | Hidden dimension of the perturbation embedding network. |
| `n_layers_pert_emb` | `int` | `2` | Number of layers in the perturbation embedding network. |
| `n_layers_covar_emb` | `int` | `1` | Number of layers in the covariate embedding network. |
| `recon_loss` | `str` | `"nb"` | Reconstruction loss: `"nb"` (Negative Binomial), `"zinb"` (Zero-Inflated NB), `"gauss"` (Gaussian). |
| `variational` | `bool` | `True` | Whether to use variational autoencoder. |
| `kl_weight` | `float` | `1.0` | Weight of KL divergence loss. |
| `adv_weight` | `float` | `1.0` | Weight of adversarial loss. |
| `dropout_rate_encoder` | `float` | `0.0` | Dropout rate for encoder. |
| `dropout_rate_decoder` | `float` | `0.0` | Dropout rate for decoder. |
| `penalty_weight` | `float` | `10.0` | Weight for gradient penalty in adversarial training. |
| `adv_steps` | `int` | `7` | Number of adversarial training steps per generative step. |
| `n_warmup_epochs` | `int` | `5` | Epochs of generative-only training before adversarial training starts. |
| `use_adversary` | `bool` | `True` | Whether to use the adversarial component. |
| `use_covariates` | `bool` | `True` | Whether to condition on covariates in an additive manner. |
| `softplus_output` | `bool` | `False` | Apply softplus activation to output to enforce non-negativity. |
| `elementwise_affine` | `bool` | `False` | Use elementwise affine transformation in layer norms. |
| `batch_key` | `str` | `"batch"` | Key in the data referring to the batch covariate. |
| `covariate_encoder` | `Literal["embedding", "mlp"]` | `"embedding"` | How to encode covariates: `"embedding"` uses `nn.Embedding`; `"mlp"` uses a small MLP on one-hot encoded covariates. |
| `adv_classifier_hidden_dim` | `int` | `128` | Hidden dimension of the adversarial classifiers. |
| `adv_classifier_n_layers` | `int` | `2` | Number of layers in the adversarial classifiers. |

##### LatentAdditive

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_layers` | `int` | `2` | Number of layers in encoder and decoder. |
| `encoder_width` | `int` | `128` | Width of hidden layers in encoder/decoder. |
| `latent_dim` | `int` | `32` | Latent dimension. |
| `dropout` | `float \| None` | `None` | Dropout rate (None = no dropout). |
| `softplus_output` | `bool` | `True` | Apply softplus to output to enforce non-negativity. |
| `sparse_additive_mechanism` | `bool` | `False` | Learn a sparse mask on the perturbation embedding (for interpretability). |
| `inject_covariates_encoder` | `bool` | `False` | Concatenate covariates to the encoder input. |
| `inject_covariates_decoder` | `bool` | `False` | Concatenate covariates to the decoder input. |
| `n_total_covariates` | `int \| None` | `None` | Total number of covariates. If None, inferred from datamodule. |

##### Biolord

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_layers` | `int` | `2` | Number of layers in encoder and decoder. |
| `encoder_width` | `int` | `128` | Width of hidden layers in encoder/decoder. |
| `latent_dim` | `int` | `32` | Latent dimension. |
| `penalty_weight` | `float` | `1.0` | Weight for the latent covariate reconstruction penalty term. |
| `noise` | `float` | `0.1` | Standard deviation of Gaussian noise added to latent representations. |
| `dropout` | `float \| None` | `None` | Dropout rate (None = no dropout). |
| `softplus_output` | `bool` | `True` | Apply softplus to output to enforce non-negativity. |
| `n_total_covariates` | `int \| None` | `None` | Total number of covariates. If None, inferred from datamodule. |
