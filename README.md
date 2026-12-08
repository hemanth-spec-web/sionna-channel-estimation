# End-to-End Autoencoder for Wireless Communication

Built using **NVIDIA Sionna 2.2.1** as part of the **NVIDIA 6G Developer Program**.

## What it does
Implements end-to-end autoencoders that jointly learn signal encoding (transmitter) and decoding (receiver) for wireless communication — on both AWGN and Rayleigh fading channels.

## Key Results
- **AWGN channel:** Autoencoder achieves ~2 dB gain over classical QPSK
- **Rayleigh fading channel:** Autoencoder consistently outperforms classical QPSK across all SNR points
- Learned constellations differ from classical QPSK — the network independently discovers better signal geometries for each channel type

## Results
![AWGN and Rayleigh Comparison](rayleigh_comparison.png)

## Architecture
- **Encoder (Transmitter):** 3-layer neural network mapping message symbols to optimized 2D signal points with unit power normalization
- **Channel:** AWGN or Rayleigh fading + AWGN noise
- **Decoder (Receiver):** 3-layer neural network recovering original message from noisy received signal
- **Training:** Two-phase — fixed SNR warmup at 7 dB, then fine-tuning across -5 to 23 dB

## Files
- `channel_estimation.py` — AWGN autoencoder experiment
- `rayleigh_ae.py` — AWGN vs Rayleigh fading comparison
- `ber_comparison.png` — AWGN result plot
- `rayleigh_comparison.png` — Full comparison plot

## Run it
```bash
python3 -m venv sionna-env
source sionna-env/bin/activate
pip install sionna
python3 rayleigh_ae.py
```

## Tech Stack
- Python 3.14, PyTorch 2.15, NVIDIA Sionna 2.2.1

## References
- [NVIDIA Sionna](https://github.com/NVlabs/sionna)
- [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program)
- O'Shea & Hoydis, "An Introduction to Deep Learning for the Physical Layer" (2017)
