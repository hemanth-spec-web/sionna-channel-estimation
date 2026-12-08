# End-to-End Autoencoder for Wireless Communication

A deep learning project built using **NVIDIA Sionna 2.2.1** as part of the **NVIDIA 6G Developer Program**.

## What it does
Implements an end-to-end autoencoder that jointly learns signal encoding (transmitter) and decoding (receiver) for wireless communication over an AWGN channel.

## Key Result
The learned autoencoder achieves **~2 dB gain** over classical QPSK modulation — meaning it reaches the same error rate with less signal power.

## How it works
- **Encoder (Transmitter):** Neural network that maps message symbols to optimized signal points
- **Channel:** AWGN noise simulation
- **Decoder (Receiver):** Neural network that recovers the original message from noisy received signal
- **Training:** Two-phase — fixed SNR warmup at 7 dB, then fine-tuning across -5 to 23 dB range

## Results
![BER Comparison](ber_comparison.png)

## Tech Stack
- Python 3.14
- NVIDIA Sionna 2.2.1
- PyTorch 2.15
- NumPy, Matplotlib

## Run it
```bash
python3 -m venv sionna-env
source sionna-env/bin/activate
pip install sionna
python3 channel_estimation.py
```

## References
- [NVIDIA Sionna](https://github.com/NVlabs/sionna)
- [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program)
- Inspired by: O'Shea & Hoydis, "An Introduction to Deep Learning for the Physical Layer" (2017)
