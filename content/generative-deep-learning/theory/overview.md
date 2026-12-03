# Overview

**A generative model learns how the data was produced so it can produce more of it.** This section follows David Foster's *Generative Deep Learning: Teaching Machines to Paint, Write, Compose, and Play* (2nd ed., O'Reilly, 2023). It starts with the foundations (what generative modeling is, and the deep learning it is built on) and then covers the six families of generative models, one per book chapter.

## Roadmap

The presentation had two parts.

**Part 1 · Foundations**

| Chapter | Topic | Page |
|---|---|---|
| 1 | Generative modeling: generative vs. discriminative, the 2D "Hello World", latent space, probability, MLE, taxonomy | [Ch. 1](01-generative-modeling.md) |
| 2 | Deep learning: the MLP, activation functions, loss, optimizer, and the CNN (convolutions, batch normalization, dropout) on CIFAR-10 | [Ch. 2](02-deep-learning.md) |

**Part 2 · The six families**

| Chapter | Family | Density | Page |
|---|---|---|---|
| 3 | Variational Autoencoders (VAE) | explicit, approximate | [Ch. 3](03-variational-autoencoders.md) |
| 4 | Generative Adversarial Networks (GAN) | implicit | [Ch. 4](04-generative-adversarial-networks.md) |
| 5 | Autoregressive models (LSTM, PixelCNN) | explicit, tractable | [Ch. 5](05-autoregressive-models.md) |
| 6 | Normalizing flow models (RealNVP, GLOW, FFJORD) | explicit, tractable | [Ch. 6](06-normalizing-flow-models.md) |
| 7 | Energy-based models (EBM) | explicit, approximate | [Ch. 7](07-energy-based-models.md) |
| 8 | Diffusion models (DDPM / DDIM) | explicit, approximate | [Ch. 8](08-diffusion-models.md) |

```mermaid
flowchart LR
  GM["Generative model"] --> EX["Explicit density"]
  GM --> IM["Implicit density"]
  EX --> TR["Tractable"]
  EX --> AP["Approximate"]
  TR --> AR["Autoregressive"]
  TR --> NF["Normalizing flows"]
  AP --> VAE["VAE"]
  AP --> EBM["Energy-based"]
  AP --> DM["Diffusion"]
  IM --> GAN["GAN"]
```

The **Interactive demos** section has four pages the group built for the presentation: a VAE latent-space lab, a GAN lab that trains live, a normalizing-flow seminar and a diffusion lab, all running in the browser.

## How each family solves the same problem

Every family wants to model `p(x)`, the distribution of the data. Computing it directly is intractable for images, so each family takes a different shortcut:

| Family | The shortcut | Generation | Main weakness |
|---|---|---|---|
| VAE | Learn a smooth latent space and bound the likelihood (ELBO) | Fast, one decoder pass | Blurry samples |
| GAN | Skip the density; a discriminator judges realism | Fast, one generator pass | Unstable training, mode collapse |
| Autoregressive | Factorize `p(x)` into one conditional per element | Slow, one pass per element | Sequential generation |
| Normalizing flow | Invertible layers with an easy Jacobian | Fast, one inverse pass | Restricted architecture |
| Energy-based | Score data with an energy; never normalize | Slow, Langevin dynamics | Costly sampling |
| Diffusion | Learn to remove a little noise at a time | Slow-ish, many denoising steps | Many network passes |

## Presentation slides

The slides were presented in Portuguese. Some figures are taken from the book; the training results (DCGAN, WGAN-GP, CGAN, LSTM, PixelCNN, diffusion) come from the group's own runs of the book's notebooks, while the CNN and EBM results are the book's.

[Generative Deep Learning: foundations, VAE, GAN and diffusion](pdfs/generative-deep-learning-slides.pdf)

[Convolutional neural networks: classifying CIFAR-10 (Ch. 2)](pdfs/cnn-slides.pdf)

[Autoregressive models: LSTM for text and PixelCNN for images](pdfs/autoregressive-models-slides.pdf)

[Energy-based models: Langevin sampling and contrastive divergence (Ch. 7)](pdfs/energy-based-models-slides.pdf)

## Further material

- Book: David Foster, *Generative Deep Learning*, 2nd ed., O'Reilly, 2023.
- Official notebooks: [github.com/davidADSP/Generative_Deep_Learning_2nd_Edition](https://github.com/davidADSP/Generative_Deep_Learning_2nd_Edition)
