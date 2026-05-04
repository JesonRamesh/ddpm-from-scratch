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

The most counterintuitive moment in building this was realising that the sampling loop deliberately adds noise back at every step, even though the entire goal is to remove it. It initially felt like a contradiction, but it became clear that without it, the model collapses and every sample converges to the same average output, and you lose all diversity. The noise is what keeps each generated image its own thing.

Reading the EDM paper after implementing DDPM also changed how I think about the field. What had felt like three separate ideas, DDPM, DDIM, and score matching, turned out to be the same underlying geometry expressed differently. That unification made the earlier design decisions feel less arbitrary and more like deliberate points on a map I could now read properly.

The most practically useful lesson came from a bug: I called sample() inside the training loop before defining it further down in the file. Python executed the file top to bottom, hit the call before the definition existed, and failed. It was a simple mistake, but it made execution order feel concrete and real in a way that reading about it never had.

## References

- Ho et al. (2020) — [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- Song et al. (2020) — [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- Karras et al. (2022) — [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)
- Annotated Diffusion Model — [Hugging Face Blog](https://huggingface.co/blog/annotated-diffusion)
