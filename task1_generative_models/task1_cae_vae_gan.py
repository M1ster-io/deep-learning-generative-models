#!/usr/bin/env python
# coding: utf-8

# # Introduction to Deep Learning, Assignment 2, Task 1
# 
# In this notebook I train a CAE, VAE and GAN on PathMNIST (colon tissue) instead of the face dataset, and try out different settings, each time changing one thing compared to a baseline.

# In[ ]:


# Introduction to Deep Learning, Assignment 2, Task 1: CAE, VAE and GAN on PathMNIST
# In Colab first run: pip install -q medmnist


# In[ ]:


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from medmnist import PathMNIST

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

torch.manual_seed(42)
np.random.seed(42)

# In Colab everything is saved on Google Drive, so it survives a lost runtime
try:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/IDL_A2'
except ImportError:
    BASE = '.'
DATA_DIR = f'{BASE}/Data'
RESULTS = f'{BASE}/results_task1'
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)


def save_fig(name):
    safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
    plt.savefig(f'{RESULTS}/{safe}.png', dpi=120, bbox_inches='tight')


# ### Dataset
# 
# PathMNIST from [MedMNIST+](https://medmnist.com): 64x64x3 images of colon tissue with 9 tissue types, 89,996 training images.

# In[ ]:


# Download PathMNIST (64x64x3) once and store it as .npy
npy_path = f'{DATA_DIR}/colon_dataset_64x64.npy'
if not os.path.exists(npy_path):
    train_data = PathMNIST(root=DATA_DIR, split='train', download=True, size=64)
    np.save(npy_path, train_data.imgs)  # (N, 64, 64, 3) uint8
print(np.load(npy_path, mmap_mode='r').shape)


# In[ ]:


# The images stay uint8 in memory (about 1 GB instead of 4.4 GB as float) and are converted per batch
def load_real_samples(path=npy_path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Dataset {path} not found')
    X = np.load(path)  # (N, H, W, C)
    return torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()  # (N, C, H, W)


def to_float(x, scale=False):
    # [0, 1] for CAE and VAE (sigmoid output), [-1, 1] for GAN (tanh output)
    x = x.to(device).float() / 255.0
    return x * 2 - 1 if scale else x


def make_loader(batch_size):
    return DataLoader(TensorDataset(dataset), batch_size=batch_size, shuffle=True, drop_last=True)


def grid_plot(images, epoch='', name='', n=3, save=True, scale=False):
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()

    # Transpose back from (N, C, H, W) to (N, H, W, C) for matplotlib
    if images.ndim == 4 and images.shape[1] in [1, 3]:
        images = np.transpose(images, (0, 2, 3, 1))

    if scale:
        # Rescale from [-1, 1] to [0, 1] for plotting
        images = (images + 1.0) / 2.0
    images = np.clip(images, 0.0, 1.0)

    fig, axes = plt.subplots(n, n, figsize=(6, 6))
    for index, ax in enumerate(axes.flat):
        if index < len(images):
            ax.imshow(images[index])
        ax.axis('off')
    fig.suptitle(f"{name} {epoch}", fontsize=14)
    plt.tight_layout()
    if save:
        save_fig(f"{name} {epoch}".strip())
    plt.show()
    plt.close(fig)


dataset = load_real_samples()
print(dataset.shape, dataset.dtype)
sample_indices = np.random.randint(0, len(dataset), 9)
grid_plot(to_float(dataset[sample_indices]), name='PathMNIST (64x64x3)', n=3)


# ## 2.1 Introduction
# 
# The encoder (downsampling) and decoder (upsampling) building blocks that are used by all three models.

# In[ ]:


class ConvEncoder(nn.Module):
    """
    Build a basic downsampling convolutional network in PyTorch
    """
    def __init__(self, in_channels=3, out_dim=512, filters=128, n_downsampling_layers=4, out_activation='sigmoid'):
        super().__init__()
        layers = []
        c_in = in_channels
        for _ in range(n_downsampling_layers):
            layers.append(nn.Conv2d(c_in, filters, kernel_size=3, stride=2, padding=1))
            layers.append(nn.ReLU(inplace=True))
            c_in = filters
        self.conv_net = nn.Sequential(*layers)
        self.flatten = nn.Flatten()
        # 64x64 after 4 downsamplings (stride 2) becomes 4x4 spatial resolution
        self.fc = nn.Linear(filters * 4 * 4, out_dim)
        self.out_activation = out_activation

    def forward(self, x):
        h = self.conv_net(x)
        h = self.flatten(h)
        out = self.fc(h)
        if self.out_activation == 'sigmoid':
            return torch.sigmoid(out)
        elif self.out_activation == 'tanh':
            return torch.tanh(out)
        return out


class ConvDecoder(nn.Module):
    """
    Build a deconvolutional network for decoding/upscaling latent vectors in PyTorch
    """
    def __init__(self, latent_dim=512, out_channels=3, filters=128, n_upsampling_layers=4, activation_out='sigmoid'):
        super().__init__()
        self.filters = filters
        self.fc = nn.Linear(latent_dim, filters * 4 * 4)
        layers = []
        for _ in range(n_upsampling_layers):
            layers.append(nn.ConvTranspose2d(filters, filters, kernel_size=3, stride=2, padding=1, output_padding=1))
            layers.append(nn.ReLU(inplace=True))
        self.deconv_net = nn.Sequential(*layers)
        self.conv_out = nn.Conv2d(filters, out_channels, kernel_size=3, stride=1, padding=1)
        self.activation_out = activation_out

    def forward(self, z):
        h = F.relu(self.fc(z))
        h = h.view(-1, self.filters, 4, 4)
        h = self.deconv_net(h)
        out = self.conv_out(h)
        if self.activation_out == 'sigmoid':
            return torch.sigmoid(out)
        elif self.activation_out == 'tanh':
            return torch.tanh(out)
        return out


# ### Defining custom functions for plotting and latent space exploration
# 
# Random samples from $\mathcal{N}(0, I)$, linear interpolation between two latent vectors and plots of the loss curves.

# In[ ]:


# Latent space: random samples, linear interpolation and loss curves
@torch.no_grad()
def sample_images(decoder, latent_dim, n=9, scale=False, name=''):
    decoder.eval()
    z = torch.randn(n, latent_dim, device=device)
    grid_plot(decoder(z), name=name, n=int(n ** 0.5), scale=scale)


@torch.no_grad()
def interpolate(decoder, latent_dim, rows=4, steps=10, scale=False, name=''):
    # z(alpha) = (1 - alpha) * z1 + alpha * z2, alpha in [0, 1]
    decoder.eval()
    z1 = torch.randn(rows, latent_dim, device=device)
    z2 = torch.randn(rows, latent_dim, device=device)
    alphas = torch.linspace(0, 1, steps, device=device).unsqueeze(1)
    fig, axes = plt.subplots(rows, steps, figsize=(steps * 1.3, rows * 1.4))
    for r in range(rows):
        z = (1 - alphas) * z1[r] + alphas * z2[r]
        imgs = decoder(z).cpu()
        if scale:
            imgs = (imgs + 1) / 2
        imgs = imgs.clamp(0, 1).permute(0, 2, 3, 1).numpy()
        for c in range(steps):
            axes[r, c].imshow(imgs[c])
            axes[r, c].axis('off')
    fig.suptitle(f"{name} interpolation (alpha 0 -> 1)")
    plt.tight_layout()
    save_fig(f"{name} interpolation")
    plt.show()
    plt.close(fig)


def plot_losses(curves, title='', ylabel='loss'):
    # curves: dict of {label: list of values per epoch}
    fig = plt.figure(figsize=(6, 3.5))
    for label, values in curves.items():
        plt.plot(range(1, len(values) + 1), values, label=label)
    plt.xlabel('epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    save_fig(f"{title} losses")
    plt.show()
    plt.close(fig)


# ### Convolutional Autoencoder example
# 
# Not a generative model, but it shows how the encoder and decoder work together.

# In[ ]:


# CAE
class CAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=128, filters=64):
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, out_dim=latent_dim, filters=filters, out_activation=None)
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels, filters=filters, activation_out='sigmoid')

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def train_cae(latent_dim=128, filters=64, lr=1e-3, batch_size=128, epochs=10):
    cae = CAE(in_channels=3, latent_dim=latent_dim, filters=filters).to(device)
    optimizer = optim.Adam(cae.parameters(), lr=lr)
    dataloader = make_loader(batch_size)
    losses = []
    for epoch in range(epochs):
        cae.train()
        total_loss, n = 0.0, 0
        for (batch_x,) in dataloader:
            batch_x = to_float(batch_x)
            optimizer.zero_grad()
            recon = cae(batch_x)
            loss = F.mse_loss(recon, batch_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
            n += len(batch_x)
        losses.append(total_loss / n)
        print(f"Epoch {epoch+1}/{epochs} - MSE: {losses[-1]:.5f}")
    return cae, losses


@torch.no_grad()
def show_reconstruction(cae, name='CAE'):
    cae.eval()
    samples = to_float(dataset[:9])
    grid_plot(cae(samples), name=f'{name} reconstructed', n=3)


# ---
# ---
# 
# ## 2.2 Variational Autoencoders (VAEs)
# 
# The encoder outputs a mean and log-variance, a latent vector is sampled with the reparameterization trick and decoded. Loss = reconstruction (BCE) + $\beta$ * KL.

# In[ ]:


# VAE
class VAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=128, filters=64, n_downsampling_layers=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.filters = filters

        # Downsampling convolutional encoder backbone
        layers = []
        c_in = in_channels
        for _ in range(n_downsampling_layers):
            layers.append(nn.Conv2d(c_in, filters, kernel_size=3, stride=2, padding=1))
            layers.append(nn.ReLU(inplace=True))
            c_in = filters
        self.encoder_backbone = nn.Sequential(*layers)
        self.flatten = nn.Flatten()

        # Linear projection heads for mean and log-variance
        self.fc_mu = nn.Linear(filters * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(filters * 4 * 4, latent_dim)

        # Deconvolutional decoder
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels, filters=filters, activation_out='sigmoid')

    def encode(self, x):
        h = self.flatten(self.encoder_backbone(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
    # Binary cross entropy reconstruction loss and analytical KL divergence, both per image
    bce = F.binary_cross_entropy(recon_x, x, reduction='sum') / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return bce + beta * kl, bce, kl


def train_vae(latent_dim=128, filters=64, lr=1e-3, batch_size=128, epochs=10, beta=1.0):
    vae = VAE(in_channels=3, latent_dim=latent_dim, filters=filters).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=lr)
    dataloader = make_loader(batch_size)
    history = []
    for epoch in range(epochs):
        vae.train()
        total, rec_total, kl_total, n = 0.0, 0.0, 0.0, 0
        for (batch_x,) in dataloader:
            batch_x = to_float(batch_x)
            optimizer.zero_grad()
            recon, mu, logvar = vae(batch_x)
            loss, rec, kl = vae_loss_function(recon, batch_x, mu, logvar, beta)
            loss.backward()
            optimizer.step()
            b = len(batch_x)
            total += loss.item() * b
            rec_total += rec.item() * b
            kl_total += kl.item() * b
            n += b
        history.append((total / n, rec_total / n, kl_total / n))
        print(f"Epoch {epoch+1}/{epochs} - VAE loss: {total/n:.2f} (recon {rec_total/n:.2f}, KL {kl_total/n:.2f})")
    return vae, history


# ---
# 
# ## 2.3 Generative Adversarial Networks (GANs)
# 
# A generator and a discriminator trained against each other, with separate Adam optimizers.

# In[ ]:


# GAN
class Discriminator(nn.Module):
    """
    Discriminator CNN in PyTorch for 64x64 RGB images
    """
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class Generator(nn.Module):
    """
    Generator deconvolutional network with Tanh output activation in [-1, 1]
    """
    def __init__(self, latent_dim=256, out_channels=3, filters=128):
        super().__init__()
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=out_channels, filters=filters, activation_out='tanh')

    def forward(self, z):
        return self.decoder(z)


def build_gan(latent_dim=128, filters=64):
    generator = Generator(latent_dim=latent_dim, out_channels=3, filters=filters).to(device)
    discriminator = Discriminator(in_channels=3, filters=filters).to(device)
    return generator, discriminator


def train_gan(generator, discriminator, latent_dim, n_epochs=10, batch_size=128, lr=2e-4, beta_1=0.5, plot_every=0, name='GAN'):
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(beta_1, 0.999))
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(beta_1, 0.999))
    criterion = nn.BCELoss()
    dataloader = make_loader(batch_size)
    fixed_z = torch.randn(9, latent_dim, device=device)  # same noise every time, to follow training
    history = []

    for epoch in range(n_epochs):
        generator.train()
        d_total, g_total, n = 0.0, 0.0, 0
        for (real_images,) in dataloader:
            real_images = to_float(real_images, scale=True)
            current_batch_size = real_images.size(0)
            real_labels = torch.ones(current_batch_size, 1, device=device)
            fake_labels = torch.zeros(current_batch_size, 1, device=device)

            # Train discriminator
            optimizer_d.zero_grad()
            d_loss_real = criterion(discriminator(real_images), real_labels)
            z = torch.randn(current_batch_size, latent_dim, device=device)
            fake_images = generator(z)
            d_loss_fake = criterion(discriminator(fake_images.detach()), fake_labels)
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_d.step()

            # Train generator, it wants the discriminator to output 1 (real)
            optimizer_g.zero_grad()
            g_loss = criterion(discriminator(fake_images), real_labels)
            g_loss.backward()
            optimizer_g.step()

            d_total += d_loss.item() * current_batch_size
            g_total += g_loss.item() * current_batch_size
            n += current_batch_size

        history.append((d_total / n, g_total / n))
        print(f"Epoch {epoch+1}/{n_epochs} - D loss: {d_total/n:.3f}, G loss: {g_total/n:.3f}")

        if plot_every and (epoch + 1) % plot_every == 0:
            generator.eval()
            with torch.no_grad():
                grid_plot(generator(fixed_z), epoch + 1, name=f'{name} epoch', n=3, scale=True)
    return history


# ---
# ---
# 
# ## Retraining on our own dataset (PathMNIST)
# 
# ### Baseline runs
# 
# Baseline: latent size 128, 64 filters, batch size 128, 10 epochs (Adam, lr 1e-3 for CAE/VAE, 2e-4 for GAN).

# In[ ]:


# Baseline CAE: latent 128, 64 filters, batch 128, lr 1e-3, 10 epochs
grid_plot(to_float(dataset[:9]), name='Original', n=3)
cae, cae_losses = train_cae()
torch.save(cae.state_dict(), f'{RESULTS}/cae_baseline.pt')
pd.Series(cae_losses, name='MSE').to_csv(f'{RESULTS}/cae_baseline_losses.csv')
plot_losses({'MSE': cae_losses}, title='CAE baseline')
show_reconstruction(cae, 'CAE baseline')


# In[ ]:


# Baseline VAE: latent 128, 64 filters, batch 128, lr 1e-3, beta 1, 10 epochs
vae, vae_hist = train_vae()
torch.save(vae.state_dict(), f'{RESULTS}/vae_baseline.pt')
pd.DataFrame(vae_hist, columns=['total', 'recon', 'KL']).to_csv(f'{RESULTS}/vae_baseline_losses.csv')
plot_losses({'total': [h[0] for h in vae_hist], 'recon': [h[1] for h in vae_hist], 'KL': [h[2] for h in vae_hist]},
            title='VAE baseline')
sample_images(vae.decoder, 128, n=9, name='VAE baseline samples')
interpolate(vae.decoder, 128, rows=4, steps=10, name='VAE baseline')


# In[ ]:


# Baseline GAN: latent 128, 64 filters, batch 128, lr 2e-4, beta1 0.5, 10 epochs
generator, discriminator = build_gan(latent_dim=128)
gan_hist = train_gan(generator, discriminator, latent_dim=128)
torch.save(generator.state_dict(), f'{RESULTS}/gan_G_baseline.pt')
torch.save(discriminator.state_dict(), f'{RESULTS}/gan_D_baseline.pt')
pd.DataFrame(gan_hist, columns=['D loss', 'G loss']).to_csv(f'{RESULTS}/gan_baseline_losses.csv')
plot_losses({'D': [h[0] for h in gan_hist], 'G': [h[1] for h in gan_hist]}, title='GAN baseline')
sample_images(generator.decoder, 128, n=9, scale=True, name='GAN baseline samples')
interpolate(generator.decoder, 128, rows=4, steps=10, scale=True, name='GAN baseline')


# ### Experiments
# 
# Each run changes one hyperparameter compared to the baseline (10 epochs each).

# In[ ]:


# CAE experiments, each changes one hyperparameter compared to the baseline
cae_experiments = {
    'latent 16':   dict(latent_dim=16),
    'latent 512':  dict(latent_dim=512),
    'filters 32':  dict(filters=32),
    'filters 128': dict(filters=128),
    'lr 1e-4':     dict(lr=1e-4),
    'lr 1e-2':     dict(lr=1e-2),
    'batch 512':   dict(batch_size=512),
}

cae_results = {'baseline': cae_losses[-1]}
for name, kw in cae_experiments.items():
    print(f"--- CAE: {name}")
    model, losses = train_cae(**kw)
    cae_results[name] = losses[-1]
    show_reconstruction(model, f'CAE {name}')
    # save after every run, so a lost connection only costs the current run
    pd.Series(cae_results, name='final MSE').to_csv(f'{RESULTS}/cae_experiments.csv')
    del model
    torch.cuda.empty_cache()

display(pd.Series(cae_results, name='final MSE').to_frame())


# In[ ]:


# VAE experiments
vae_experiments = {
    'latent 16':  dict(latent_dim=16),
    'latent 512': dict(latent_dim=512),
    'beta 0.1':   dict(beta=0.1),
    'beta 5':     dict(beta=5.0),
    'lr 1e-4':    dict(lr=1e-4),
}

vae_results = {'baseline': dict(zip(['total', 'recon', 'KL'], vae_hist[-1]))}
for name, kw in vae_experiments.items():
    print(f"--- VAE: {name}")
    model, hist = train_vae(**kw)
    vae_results[name] = dict(zip(['total', 'recon', 'KL'], hist[-1]))
    latent_dim = kw.get('latent_dim', 128)
    sample_images(model.decoder, latent_dim, n=9, name=f'VAE {name} samples')
    interpolate(model.decoder, latent_dim, rows=3, steps=10, name=f'VAE {name}')
    pd.DataFrame(vae_results).T.to_csv(f'{RESULTS}/vae_experiments.csv')
    del model
    torch.cuda.empty_cache()

display(pd.DataFrame(vae_results).T)


# In[ ]:


# GAN experiments
gan_experiments = {
    'lr 1e-4':    dict(lr=1e-4),
    'lr 1e-3':    dict(lr=1e-3),
    'latent 16':  dict(latent_dim=16),
    'latent 512': dict(latent_dim=512),
    'beta1 0.9':  dict(beta_1=0.9),
}

gan_results = {'baseline': dict(zip(['D loss', 'G loss'], gan_hist[-1]))}
for name, kw in gan_experiments.items():
    print(f"--- GAN: {name}")
    kw = dict(kw)
    latent_dim = kw.pop('latent_dim', 128)
    g, d = build_gan(latent_dim)
    hist = train_gan(g, d, latent_dim, **kw)
    gan_results[name] = dict(zip(['D loss', 'G loss'], hist[-1]))
    sample_images(g.decoder, latent_dim, n=9, scale=True, name=f'GAN {name} samples')
    interpolate(g.decoder, latent_dim, rows=3, steps=10, scale=True, name=f'GAN {name}')
    pd.DataFrame(gan_results).T.to_csv(f'{RESULTS}/gan_experiments.csv')
    del g, d
    torch.cuda.empty_cache()

display(pd.DataFrame(gan_results).T)


# ### Longer GAN run
# 
# Best GAN setting (lr 1e-3) trained for 30 epochs.

# In[ ]:


# Longer run (30 epochs) with the best GAN setting, lr 1e-3, with samples every 10 epochs
g_long, d_long = build_gan(latent_dim=128)
long_hist = train_gan(g_long, d_long, latent_dim=128, n_epochs=30, lr=1e-3, plot_every=10, name='GAN lr 1e-3 long')
torch.save(g_long.state_dict(), f'{RESULTS}/gan_G_lr1e-3_long.pt')
pd.DataFrame(long_hist, columns=['D loss', 'G loss']).to_csv(f'{RESULTS}/gan_lr1e-3_long_losses.csv')
plot_losses({'D': [h[0] for h in long_hist], 'G': [h[1] for h in long_hist]}, title='GAN lr 1e-3 long')
sample_images(g_long.decoder, 128, n=9, scale=True, name='GAN lr 1e-3 long samples')
interpolate(g_long.decoder, 128, rows=4, steps=10, scale=True, name='GAN lr 1e-3 long')

