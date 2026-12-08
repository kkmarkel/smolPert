import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
from scvi.nn import FCLayers

# adapted from CPA by TheisLab https://github.com/theislab/cpa/blob/fbd7c0250edc23eff003a10c99655579c53afd63/cpa/_utils.py#L135
class PerturbationNetwork(nn.Module):
    def __init__(self,
                 n_perts,
                 n_latent,
                 doser_type='logsigm',
                 n_hidden=None,
                 n_layers=None,
                 dropout_rate: float = 0.0,
                 ):
        super().__init__()
        self.n_latent = n_latent
        
        if drug_embeddings:
            self.pert_embedding = drug_embeddings
            self.pert_transformation = nn.Linear(drug_embeddings.embedding_dim, n_latent)
        else:
            self.pert_embedding = nn.Embedding(n_perts, n_latent, padding_idx=0)
            
        self.doser_type = doser_type
        if self.doser_type == 'mlp':
            self.dosers = nn.ModuleList()
            for _ in range(n_perts):
                self.dosers.append(
                    FCLayers(
                        n_in=1,
                        n_out=1,
                        n_hidden=n_hidden,
                        n_layers=n_layers,
                        use_batch_norm=False,
                        use_layer_norm=True,
                        dropout_rate=dropout_rate
                    )
                )
        else:
            self.dosers = GeneralizedSigmoid(n_perts, non_linearity=self.doser_type)

    def forward(self, perts, dosages):
        """
            perts: (batch_size, max_comb_len)
            dosages: (batch_size, max_comb_len)
        """
        bs, max_comb_len = perts.shape
        perts = perts.long()
        scaled_dosages = self.dosers(dosages, perts)  # (batch_size, max_comb_len)

        pert_embeddings = self.pert_embedding(perts)  # (batch_size, max_comb_len, n_drug_emb_dim)

        if self.use_rdkit:
            drug_embeddings = self.pert_transformation(drug_embeddings.view(bs * max_comb_len, -1)).view(bs, max_comb_len, -1)

        z_drugs = torch.einsum('bm,bme->bme', [scaled_dosages, pert_embeddings])  # (batch_size, n_latent)

        z_drugs = torch.einsum('bmn,bm->bmn', z_drugs, (perts != 0).int()).sum(dim=1)  # mask single perts

        return z_drugs # (batch_size, n_latent)
    

class GeneralizedSigmoid(nn.Module):
    """
    Sigmoid, log-sigmoid or linear functions for encoding dose-response for
    drug perurbations.
    """

    def __init__(self, n_drugs, non_linearity='sigmoid'):
        """Sigmoid modeling of continuous variable.
        Params
        ------
        nonlin : str (default: logsigm)
            One of logsigm, sigm.
        """
        super(GeneralizedSigmoid, self).__init__()
        self.non_linearity = non_linearity
        self.n_drugs = n_drugs

        self.beta = torch.nn.Parameter(
            torch.ones(1, n_drugs),
            requires_grad=True
        )
        self.bias = torch.nn.Parameter(
            torch.zeros(1, n_drugs),
            requires_grad=True
        )

        self.vmap = None

    def forward(self, x, y):
        """
            Parameters
            ----------
            x: (batch_size, max_comb_len)
            y: (batch_size, max_comb_len)
        """
        y = y.long()
        if self.non_linearity == 'logsigm':
            bias = self.bias[0][y]
            beta = self.beta[0][y]
            c0 = bias.sigmoid()
            return (torch.log1p(x) * beta + bias).sigmoid() - c0
        elif self.non_linearity == 'sigm':
            bias = self.bias[0][y]
            beta = self.beta[0][y]
            c0 = bias.sigmoid()
            return (x * beta + bias).sigmoid() - c0
        else:
            return x

    def one_drug(self, x, i):
        if self.non_linearity == 'logsigm':
            c0 = self.bias[0][i].sigmoid()
            return (torch.log1p(x) * self.beta[0][i] + self.bias[0][i]).sigmoid() - c0
        elif self.non_linearity == 'sigm':
            c0 = self.bias[0][i].sigmoid()
            return (x * self.beta[0][i] + self.bias[0][i]).sigmoid() - c0
        else:
            return x


class ZeroInflatedNegativeBinomial(dist.Distribution):
    def __init__(self, base_dist, zero_prob_logits):
        super(ZeroInflatedNegativeBinomial, self).__init__()
        self.base_dist = base_dist
        self.zero_prob_logits = zero_prob_logits
        self._mean = None
        self._variance = None

    def sample(self, sample_shape=torch.Size()):
        # note: this is not actually sampling from NB
        base_samples = self.base_dist.sample(sample_shape)
        zero_mask = torch.bernoulli(torch.sigmoid(self.zero_prob_logits)).bool()
        return torch.where(zero_mask, torch.zeros_like(base_samples), base_samples)

    def log_prob(self, value, eps=1e-8):
        # the original way but can be numerically unstable
        # base_log_prob = self.base_dist.log_prob(value)
        # zero_probs = torch.sigmoid(self.zero_prob_logits)
        # log_prob_non_zero = torch.log1p(-zero_probs + 1e-8) + base_log_prob
        # log_prob = torch.where(
        #     value == 0,
        #     torch.log(zero_probs + (1 - zero_probs) * torch.exp(base_log_prob) + 1e-8),
        #     log_prob_non_zero
        # )

        # Adapted from SCVI's implementation of ZINB log_prob
        base_log_prob = self.base_dist.log_prob(value)
        softplus_neg_logits = F.softplus(-self.zero_prob_logits)
        case_zero = (
            F.softplus(-self.zero_prob_logits + base_log_prob) - softplus_neg_logits
        )
        mul_case_zero = torch.mul((value < eps).type(torch.float32), case_zero)
        case_non_zero = -self.zero_prob_logits - softplus_neg_logits + base_log_prob
        mul_case_non_zero = torch.mul((value > eps).type(torch.float32), case_non_zero)
        log_prob = mul_case_zero + mul_case_non_zero

        return log_prob

    @property
    def mean(self):
        if self._mean is None:
            base_mean = self.base_dist.mean
            self._mean = (1 - torch.sigmoid(self.zero_prob_logits)) * base_mean
        return self._mean

    @property
    def variance(
        self,
    ):  # https://docs.pyro.ai/en/dev/_modules/pyro/distributions/zero_inflated.html#ZeroInflatedNegativeBinomial
        if self._variance is None:
            base_mean = self.base_dist.mean
            base_variance = self.base_dist.variance
            self._variance = (1 - torch.sigmoid(self.zero_prob_logits)) * (
                base_mean**2 + base_variance
            ) - self.mean**2
        return self._variance