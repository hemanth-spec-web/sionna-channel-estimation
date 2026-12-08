import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

M = 4
N = 2
SNR_DB_RANGE = list(range(-5, 25, 2))

def rayleigh_fading(tx, snr_db):
    batch = tx.shape[0]
    # Scalar real Rayleigh fading gain per sample
    h = torch.abs(torch.randn(batch, 1) + 1j * torch.randn(batch, 1)).real / np.sqrt(2)
    snr = 10 ** (snr_db / 10.0)
    std = 1.0 / np.sqrt(2 * snr)
    noise = std * torch.randn_like(tx)
    return h * tx + noise

def awgn(tx, snr_db):
    snr = 10 ** (snr_db / 10.0)
    std = 1.0 / np.sqrt(2 * snr)
    return tx + std * torch.randn_like(tx)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(M, 64), nn.ELU(),
            nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, N)
        )
    def forward(self, x):
        out = self.net(x)
        return out / out.norm(dim=1, keepdim=True) * np.sqrt(N)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N, 64), nn.ELU(),
            nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, M)
        )
    def forward(self, x):
        return self.net(x)

def train(encoder, decoder, channel_fn, label, epochs_phase1=5000, epochs_phase2=5000):
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3
    )
    loss_fn = nn.CrossEntropyLoss()

    print(f"\nPhase 1: Warmup at 7 dB [{label}]...")
    for epoch in range(epochs_phase1):
        labels = torch.randint(0, M, (1024,))
        one_hot = torch.zeros(1024, M)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        tx = encoder(one_hot)
        rx = channel_fn(tx, 7.0)
        loss = loss_fn(decoder(rx), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 1000 == 0:
            print(f"  Epoch {epoch+1}/{epochs_phase1} | Loss {loss.item():.4f}")

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=2e-4
    )
    print(f"Phase 2: Fine-tune across SNR range [{label}]...")
    for epoch in range(epochs_phase2):
        snr_db = float(np.random.choice(SNR_DB_RANGE))
        labels = torch.randint(0, M, (1024,))
        one_hot = torch.zeros(1024, M)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        tx = encoder(one_hot)
        rx = channel_fn(tx, snr_db)
        loss = loss_fn(decoder(rx), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 1000 == 0:
            print(f"  Epoch {epoch+1}/{epochs_phase2} | SNR {snr_db:5.1f} dB | Loss {loss.item():.4f}")

def evaluate(encoder, decoder, channel_fn):
    encoder.eval()
    decoder.eval()
    bler = []
    with torch.no_grad():
        for snr_db in SNR_DB_RANGE:
            labels = torch.randint(0, M, (20000,))
            one_hot = torch.zeros(20000, M)
            one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
            tx = encoder(one_hot)
            rx = channel_fn(tx, snr_db)
            pred = decoder(rx).argmax(dim=1)
            err = (pred != labels).float().mean().item()
            bler.append(max(err, 1e-5))
    return bler

def classical_bler(channel_fn, n=20000):
    QPSK = torch.tensor([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]]) / np.sqrt(2)
    bler = []
    with torch.no_grad():
        for snr_db in SNR_DB_RANGE:
            labels = torch.randint(0, M, (n,))
            tx = QPSK[labels]
            rx = channel_fn(tx, snr_db)
            dists = torch.cdist(rx, QPSK)
            pred = dists.argmin(dim=1)
            err = (pred != labels).float().mean().item()
            bler.append(max(err, 1e-5))
    return bler

# Train AWGN autoencoder
enc_awgn = Encoder()
dec_awgn = Decoder()
train(enc_awgn, dec_awgn, awgn, "AWGN")
bler_ae_awgn = evaluate(enc_awgn, dec_awgn, awgn)
bler_qpsk_awgn = classical_bler(awgn)

# Train Rayleigh autoencoder
enc_ray = Encoder()
dec_ray = Decoder()
train(enc_ray, dec_ray, rayleigh_fading, "Rayleigh")
bler_ae_ray = evaluate(enc_ray, dec_ray, rayleigh_fading)
bler_qpsk_ray = classical_bler(rayleigh_fading)

# Learned constellations
with torch.no_grad():
    const_awgn = enc_awgn(torch.eye(M)).numpy()
    const_ray  = enc_ray(torch.eye(M)).numpy()

QPSK = np.array([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]]) / np.sqrt(2)

print("\nResults summary:")
for i, snr in enumerate(SNR_DB_RANGE):
    print(f"SNR {snr:3d} dB | AWGN QPSK: {bler_qpsk_awgn[i]:.4f} AE: {bler_ae_awgn[i]:.4f} | "
          f"Rayleigh QPSK: {bler_qpsk_ray[i]:.4f} AE: {bler_ae_ray[i]:.4f}")

# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# AWGN BER
axes[0].semilogy(SNR_DB_RANGE, bler_qpsk_awgn, 'b-o', linewidth=2, label='Classical QPSK')
axes[0].semilogy(SNR_DB_RANGE, bler_ae_awgn,   'r-s', linewidth=2, label='Autoencoder')
axes[0].set_xlabel('SNR (dB)', fontsize=12)
axes[0].set_ylabel('Block Error Rate', fontsize=12)
axes[0].set_title('AWGN Channel', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, which='both')
axes[0].set_ylim([1e-5, 1])

# Rayleigh BER
axes[1].semilogy(SNR_DB_RANGE, bler_qpsk_ray, 'b-o', linewidth=2, label='Classical QPSK')
axes[1].semilogy(SNR_DB_RANGE, bler_ae_ray,   'r-s', linewidth=2, label='Autoencoder')
axes[1].set_xlabel('SNR (dB)', fontsize=12)
axes[1].set_ylabel('Block Error Rate', fontsize=12)
axes[1].set_title('Rayleigh Fading Channel', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, which='both')
axes[1].set_ylim([1e-5, 1])

# Constellations
axes[2].scatter(const_awgn[:,0], const_awgn[:,1], s=200, c='red',   marker='o', label='AE-AWGN', zorder=5)
axes[2].scatter(const_ray[:,0],  const_ray[:,1],  s=200, c='green', marker='s', label='AE-Rayleigh', zorder=5)
axes[2].scatter(QPSK[:,0],       QPSK[:,1],       s=200, c='blue',  marker='^', label='Classical QPSK', zorder=5)
axes[2].set_xlabel('I (In-phase)', fontsize=12)
axes[2].set_ylabel('Q (Quadrature)', fontsize=12)
axes[2].set_title('Learned Constellations\nvs Classical QPSK', fontsize=12)
axes[2].legend(fontsize=10)
axes[2].grid(True)
axes[2].axhline(0, color='k', linewidth=0.5)
axes[2].axvline(0, color='k', linewidth=0.5)

plt.suptitle('End-to-End Autoencoder: AWGN vs Rayleigh Fading\nNVIDIA Sionna 2.2.1 | NVIDIA 6G Developer Program',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('rayleigh_comparison.png', dpi=150, bbox_inches='tight')
print("\nDone. Plot saved as rayleigh_comparison.png")
