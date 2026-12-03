"""Architecture and active losses from the original hierarchical WAE."""
import torch
import torch.nn as nn
import torch.nn.functional as F

DIM_ELEM, DIM_PROC, DIM_LATENT, DIM_PROP = 8, 3, 4, 2
TI_IDX, HF_IDX, ZR_IDX = 0, 3, 5

class Decoder(nn.Module):

    def __init__(self, latent_dim=DIM_LATENT, hidden_dim=400, output_dim=DIM_ELEM + DIM_PROC, softmax_dim=DIM_ELEM, temperature=0.8, tihfzr_range=(0.45, 0.55)):
        super().__init__()
        self.output_dim = output_dim
        self.softmax_dim = softmax_dim
        self.temperature = temperature
        self.tihfzr_range = tihfzr_range
        self.shared_layers = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.tihfzr_total_head = nn.Linear(hidden_dim, 1)
        self.tihfzr_group_head = nn.Linear(hidden_dim, 3)
        self.other_elements_head = nn.Linear(hidden_dim, DIM_ELEM - 3)
        self.process_head = nn.Linear(hidden_dim, DIM_PROC)

    def forward(self, z):
        features = self.shared_layers(z)
        tihfzr_total_logit = self.tihfzr_total_head(features)
        tihfzr_total = torch.sigmoid(tihfzr_total_logit).squeeze(-1) * (self.tihfzr_range[1] - self.tihfzr_range[0]) + self.tihfzr_range[0]
        tihfzr_group_logits = self.tihfzr_group_head(features)
        tihfzr_group_probs = F.softmax(tihfzr_group_logits / self.temperature, dim=1)
        other_elements_logits = self.other_elements_head(features)
        other_elements_probs = F.softmax(other_elements_logits / self.temperature, dim=1)
        process_params = self.process_head(features)
        batch_size = z.size(0)
        elements = torch.zeros(batch_size, DIM_ELEM, device=z.device)
        tihfzr_individual = tihfzr_group_probs * tihfzr_total.unsqueeze(1)
        elements[:, TI_IDX] = tihfzr_individual[:, 0]
        elements[:, HF_IDX] = tihfzr_individual[:, 1]
        elements[:, ZR_IDX] = tihfzr_individual[:, 2]
        remaining_total = 1.0 - tihfzr_total
        other_elements_individual = other_elements_probs * remaining_total.unsqueeze(1)
        other_indices = [1, 2, 4, 6, 7]
        for (i, idx) in enumerate(other_indices):
            elements[:, idx] = other_elements_individual[:, i]
        x_recon = torch.cat([elements, process_params], dim=1)
        return x_recon

class Encoder(nn.Module):

    def __init__(self, input_dim=DIM_ELEM + DIM_PROC, hidden_dim=400, latent_dim=DIM_LATENT, prop_dim=DIM_PROP):
        super().__init__()
        self.linear = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.fc_z = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.linear(x)
        z = self.fc_z(h)
        return z

class Predictor(nn.Module):

    def __init__(self, latent_dim=DIM_LATENT, hidden_dim=400, output_dim=DIM_PROP):
        super().__init__()
        self.fc_z = nn.Linear(latent_dim, hidden_dim)
        self.fc_prop = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, z):
        h = self.fc_z(z)
        return self.fc_prop(h)

class WVAE(nn.Module):

    def __init__(self, input_dim=DIM_ELEM + DIM_PROC, hidden_dim=400, latent_dim=DIM_LATENT, tihfzr_range=(0.45, 0.55)):
        super().__init__()
        self.encoder = Encoder(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim, prop_dim=DIM_PROP)
        self.decoder = Decoder(latent_dim=latent_dim, hidden_dim=hidden_dim, output_dim=input_dim, tihfzr_range=tihfzr_range)
        self.predictor = Predictor(latent_dim=latent_dim, hidden_dim=hidden_dim, output_dim=DIM_PROP)

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        y_pred = self.predictor(z)
        return (x_recon, z, y_pred)

def compute_kernel(x, y):
    x_size = x.size(0)
    y_size = y.size(0)
    dim = x.size(1)
    x = x.unsqueeze(1)
    y = y.unsqueeze(0)
    tiled_x = x.expand(x_size, y_size, dim)
    tiled_y = y.expand(x_size, y_size, dim)
    kernel_input = (tiled_x - tiled_y).pow(2).mean(2) / float(dim)
    return torch.exp(-kernel_input)

def compute_mmd(z, prior_samples):
    z_kernel = compute_kernel(z, z)
    prior_kernel = compute_kernel(prior_samples, prior_samples)
    cross_kernel = compute_kernel(z, prior_samples)
    mmd = z_kernel.mean() + prior_kernel.mean() - 2 * cross_kernel.mean()
    return mmd

def mixed_loss(output, target, softmax_dim=DIM_ELEM, label_smoothing=0.001):
    """Return binary cross-entropy for elements and MSE for process parameters."""
    elem_target = target[:, :softmax_dim]
    proc_target = target[:, softmax_dim:]
    elem_pred = output[:, :softmax_dim]
    elem_pred = torch.clamp(elem_pred, 1e-06, 1.0 - 1e-06)
    elem_target = torch.clamp(elem_target, 1e-06, 1.0 - 1e-06)
    bce_loss = nn.BCELoss()(elem_pred, elem_target)
    mse = nn.MSELoss()(output[:, softmax_dim:], proc_target)
    return (bce_loss, mse)
