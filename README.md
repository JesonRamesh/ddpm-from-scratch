# DDPM from Scratch — PyTorch Implementation

A minimal implementation of Denoising Diffusion Probabilistic Models (Ho et al., 2020)
trained on MNIST, built from scratch in PyTorch as part of a self-directed ML curriculum.

## Results

![Generated MNIST digits](final_samples.png)

*16 samples generated from pure Gaussian noise after 5 training epochs.*

![Denoising process](denoising_steps.png)

*The reverse diffusion process — from pure noise (t=999) to a clean digit (t=0).*

## What this implements

- **Forward process** — closed-form noise addition using a cosine beta schedule
- **U-Net** with ConvNext blocks and sinusoidal time embeddings
- **Training loop** — predicts the noise added at each timestep (Huber loss)
- **Ancestral sampling** — reverse diffusion from pure noise to generated image

## Key design decisions

**Cosine schedule over linear:** Following Nichol & Dhariwal (2021), the cosine
schedule adds noise more gradually at early and late timesteps, preserving more
signal for the network to learn from.

**Noise prediction over x0 prediction:** The network predicts the noise ε added
at each step rather than the clean image directly. Ho et al. showed this produces
better sample quality and is more numerically stable.

**Huber loss over MSE:** Smooth L1 loss reduces sensitivity to outlier noise
predictions during early training when the network output is far from correct.

## Bugs fixed during implementation

Three non-trivial bugs found and resolved:

1. **Device mismatch in `extract()`** — schedule tensors were on CPU while `t`
   was on GPU after moving tensors to device. Fixed by gathering on the correct device.

2. **Wrong posterior mean formula** — bracket placement in `p_mean_variance()`
   changed the mathematical meaning. Corrected to match Algorithm 2 in Ho et al.

3. **Function defined after first call** — `sample()` was called inside the training
   loop before its definition. Resolved by moving all sampling functions above the loop.

## What I learned

[Write 3–4 sentences here in your own words. For example: what the posterior variance
term does, what surprised you about the implementation, what the EDM paper clarified
about the design decisions you made.]

## References

- Ho et al. (2020) — [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- Song et al. (2020) — [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- Karras et al. (2022) — [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)
- Annotated Diffusion Model — [Hugging Face Blog](https://huggingface.co/blog/annotated-diffusion)
