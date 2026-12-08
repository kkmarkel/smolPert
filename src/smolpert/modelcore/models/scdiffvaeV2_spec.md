# scDiffVAEV2 model contract

## Purpose

scDiffVAEV2 predicts a treated cell state from a matched control cell, a perturbation, and optional non-treatment covariates. It is a **conditional latent diffusion** model, not a residual latent-refinement model.

## Inputs and conditions

For a paired training observation:

- `x_control`: matched control expression; encoder input.
- `x_target`: treated expression; reconstruction and diffusion target.
- `covariates`: non-treatment context, such as cell type.
- `perturbation`: projected perturbation embedding.

The encoder receives separate conditions:

```text
control_cond = [covariates, zero_perturbation]
target_cond  = [covariates, perturbation]
```

This lets the target encoder represent the observed treated cell for training, while the control encoder remains free of treated-perturbation leakage.

## Latent model

The public `scDiffVAEV2` defaults to a VAE with a 100-step normalized-cosine schedule.

```text
z_control = encoder(x_control, control_cond)
z_target  = encoder(x_target, target_cond)

z_t = sqrt(alpha_bar_t) * z_target + sqrt(1 - alpha_bar_t) * noise
noise_hat = denoiser(z_t, t | z_control, perturbation, covariates)
```

`epsilon` and `v` parameterizations are supported. During VAE training, the encoder reparameterizes both latents and adds KL loss; evaluation uses posterior means.

## Training and generation

Training and validation decode the clean `z_target`; they do not invoke reverse sampling. The diffusion objective trains on the noised target latent and is weighted by `lambda_diff`.

Generation starts from terminal Gaussian noise and applies the conditioned reverse sampler:

```text
z_T ~ N(0, I)
reverse(z_T | z_control, perturbation, covariates) -> z_generated
decode(z_generated, covariates) -> predicted expression
```

Perturbation identity is supplied to the denoiser, not directly to the decoder. The decoder receives only the generated latent and non-treatment covariates.

## Reconstruction and objective

`reconstruction_loss="auto"` resolves to Gaussian. NB/ZINB are available only when count and library-size semantics are intentional.

```text
loss = reconstruction_loss + lambda_kl * KL + lambda_diff * diffusion_loss
```

There is no positional drug-sparsity loss.

## Operational requirements

- Active experiments require paired controls: `data.add_controls: true`.
- The main SciPlex experiment matches controls by `cell_type`.
- Cached splits pre-dating that matching rule must be regenerated.
- `predict` and `predict_perturbation` use reverse diffusion; ordinary training/validation forward passes do not.

## Validation boundary

Local tests establish semantic wiring, schedule behavior, and seeded latent-space shift recovery. They do **not** establish end-to-end encoder/decoder recovery, biological validity, calibration, or real-data generalization. Those require a fresh split and frozen real-data pilot.