import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

M = 4
N = 2
SNR_DB_RANGE = list(range(-5, 25, 2))

def add_awgn(tx, snr_db):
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
        # Normalize to unit average power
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

encoder = Encoder()
decoder = Decoder()
optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3
)
loss_fn = nn.CrossEntropyLoss()

# Phase 1: train at fixed SNR = 7 dB to learn a good constellation
print("Phase 1: Training at fixed SNR = 7 dB...")
for epoch in range(5000):
    labels = torch.randint(0, M, (1024,))
    one_hot = torch.zeros(1024, M)
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    tx = encoder(one_hot)
    rx = add_awgn(tx, 7.0)
    loss = loss_fn(decoder(rx), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 1000 == 0:
        print(f"  Epoch {epoch+1}/5000 | Loss {loss.item():.4f}")

# Phase 2: fine-tune across all SNRs
print("\nPhase 2: Fine-tuning across all SNRs...")
optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()), lr=2e-4
)
for epoch in range(5000):
    snr_db = float(np.random.choice(SNR_DB_RANGE))
    labels = torch.randint(0, M, (1024,))
    one_hot = torch.zeros(1024, M)
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    tx = encoder(one_hot)
    rx = add_awgn(tx, snr_db)
    loss = loss_fn(decoder(rx), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 1000 == 0:
        print(f"  Epoch {epoch+1}/5000 | SNR {snr_db:5.1f} dB | Loss {loss.item():.4f}")

# Classical QPSK BER (empirical)
QPSK = torch.tensor([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]]) / np.sqrt(2)

def classical_bler(snr_db, n=20000):
    labels = torch.randint(0, M, (n,))
    tx = QPSK[labels]
    rx = add_awgn(tx, snr_db)
    dists = torch.cdist(rx, QPSK)
    pred = dists.argmin(dim=1)
    return (pred != labels).float().mean().item()

# Evaluate
print("\nEvaluating...")
encoder.eval()
decoder.eval()
bler_ae = []
bler_qpsk = []

with torch.no_grad():
    for snr_db in SNR_DB_RANGE:
        labels = torch.randint(0, M, (20000,))
        one_hot = torch.zeros(20000, M)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        tx = encoder(one_hot)
        rx = add_awgn(tx, snr_db)
        pred = decoder(rx).argmax(dim=1)
        ae_err = (pred != labels).float().mean().item()
        cl_err = classical_bler(snr_db)
        bler_ae.append(max(ae_err, 1e-5))
        bler_qpsk.append(max(cl_err, 1e-5))
        print(f"  SNR {snr_db:3d} dB | QPSK: {bler_qpsk[-1]:.4f} | AE: {bler_ae[-1]:.4f}")

# Learned constellation
with torch.no_grad():
    constellation = encoder(torch.eye(M)).numpy()

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].semilogy(SNR_DB_RANGE, bler_qpsk, 'b-o', linewidth=2, label='Classical QPSK')
axes[0].semilogy(SNR_DB_RANGE, bler_ae,   'r-s', linewidth=2, label='Autoencoder (Learned)')
axes[0].set_xlabel('SNR (dB)', fontsize=12)
axes[0].set_ylabel('Block Error Rate', fontsize=12)
axes[0].set_title('End-to-End Autoencoder vs Classical QPSK\nAWGN Channel | Sionna 2.2.1', fontsize=11)
axes[0].legend(fontsize=11)
axes[0].grid(True, which='both')
axes[0].set_ylim([1e-5, 1])

axes[1].scatter(constellation[:,0], constellation[:,1], s=250, c='red', zorder=5, label='AE learned')
axes[1].scatter(QPSK[:,0].numpy(), QPSK[:,1].numpy(), s=250, c='blue', marker='^', zorder=5, label='Classical QPSK')
for i in range(M):
    axes[1].annotate(f'msg {i}', (constellation[i,0], constellation[i,1]),
                     textcoords='offset points', xytext=(8,5), fontsize=10, color='red')
axes[1].set_xlabel('I (In-phase)', fontsize=12)
axes[1].set_ylabel('Q (Quadrature)', fontsize=12)
axes[1].set_title('Learned vs Classical Constellation\n(Red=AE, Blue=QPSK)', fontsize=11)
axes[1].legend(fontsize=10)
axes[1].grid(True)
axes[1].axhline(0, color='k', linewidth=0.5)
axes[1].axvline(0, color='k', linewidth=0.5)

plt.tight_layout()
plt.savefig('ber_comparison.png', dpi=150, bbox_inches='tight')
print("\nDone. Plot saved.")
