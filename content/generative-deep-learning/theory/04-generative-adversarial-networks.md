# Ch. 4 · Generative adversarial networks

Two networks that compete: a generator that forges images and a discriminator that tries to catch the fakes. The chapter builds three architectures: DCGAN (the base), WGAN-GP (a better score) and CGAN (control over what is generated).

**Main topics**

- The forger and the detective: generator vs. discriminator.
- The DCGAN architecture and the alternating training loop.
- When the balance breaks: a dominant discriminator and mode collapse.
- The loss of each network, and why the generator's loss misleads.
- WGAN-GP: the Wasserstein critic and the gradient penalty.
- CGAN: conditioning on a label.

## The idea: the forger and the detective

![The forger and the detective](figures/gan-idea.jpg)

- The **generator (G)** turns random noise into a fake image and tries to fool the detective.
- The **discriminator (D)** receives real and fake images and outputs a probability that the image is real (1 = real, 0 = fake).

Each one improves by competing with the other. A GAN never writes down `p(x)`: it learns to **sample** from it directly (implicit density).

## DCGAN: the two networks

The Deep Convolutional GAN trained by the group uses the book's dataset: **40,000 photos of LEGO bricks**, 64 × 64 grayscale.

![The discriminator shrinks an image to a score; the generator grows noise into an image](figures/gan-networks.jpg)

| Network | Path | Main layers |
|---|---|---|
| Discriminator | 64×64 image → 32×32 → 16×16 → 8×8 → 4×4 → 1 number | Strided `Conv2D`, LeakyReLU, dropout, sigmoid output |
| Generator | 100 random numbers → 4×4 → 8×8 → 16×16 → 32×32 → 64×64 image | `Conv2DTranspose` (upsampling), batch norm, tanh output |

## Training: one network at a time

![Alternating training](figures/gan-training.jpg)

```mermaid
flowchart LR
  A["1 · G creates<br/>noise → fakes"] --> B["2 · D scores<br/>real and fake"]
  B --> C["3 · D learns<br/>G frozen"]
  C --> D["4 · G learns<br/>D frozen"]
  D -->|"next batch"| A
```

Only one network changes at a time. If both moved together, one could become too strong and stall the other's progress. Both use Adam with learning rate 0.0002 and `β1 = 0.5`.

## The loss of each network

![Losses of the detective and the forger](figures/gan-loss.jpg)

Both use **binary cross-entropy**: the further the prediction is from the target, the larger the penalty.

| Network | Target for real images | Target for fake images | Wants |
|---|---|---|---|
| Discriminator | 1 | 0 | To tell them apart |
| Generator | — | 1 | D to call its fakes real |

The same fake image has opposite targets: **D wants 0, G wants 1**.

## When the balance breaks

![The discriminator too strong; mode collapse](figures/gan-failures.jpg)

| Problem | What happens |
|---|---|
| Detective too strong | D scores every fake 0.00, its gradients vanish, and G gets no hint of what to change |
| Forger finds a trick (**mode collapse**) | G finds one image that always fools D and generates it for every noise input |
| Uninformative loss | The losses do not say whether images are improving (next item) |
| Hyperparameters | Small changes can break training |

## The forger's loss is misleading

![Loss curves of the group's 200-epoch DCGAN run](figures/gan-loss-curves.jpg)

In the group's run, the **generator's loss rose** from about 1 to about 2.7 over 200 epochs while the images **got better**. The loss measures G against **today's** D, and D keeps improving too (its loss falls), so it gets harder to fool. The loss does not measure image quality.

![DCGAN results at epochs 1, 10, 50 and 200](figures/gan-dcgan-result.jpg)

The same input noise was used at every epoch, so only the learning changes: blobs at epoch 1, brick shapes by epoch 50, and studs and edges at epoch 200. The book trains for 300 epochs.

## WGAN-GP: a score that follows quality

![The critic and the Wasserstein distance](figures/gan-wgan-critic.jpg)

The Wasserstein GAN replaces the discriminator with a **critic**:

- The critic outputs an **unbounded score** instead of a probability (no sigmoid).
- The loss becomes the **distance between the average scores** of real and fake images (the Wasserstein loss).
- As the generator improves, the two score distributions approach each other and the distance falls smoothly, so the loss now follows image quality.

```text
critic loss    = mean(critic(fake)) − mean(critic(real)) + λ · GP
generator loss = − mean(critic(fake))
```

**The speed limit (gradient penalty).** For this distance to be valid, the critic must be 1-Lipschitz: its score cannot change abruptly. WGAN-GP enforces that softly. It mixes real and fake images, measures the critic's gradient on those mixed images, and penalizes any slope whose norm differs from 1. The book uses `λ = 10`.

![Without and with the gradient penalty](figures/gan-gradient-penalty.jpg)

Without the limit, the score can be flat along most of the path from fake to real, and the generator gets no direction. Because the critic's gradients stay informative, it can be trained **several times per generator update** (the book suggests three to five; its code uses three).

![WGAN-GP results on CelebA](figures/gan-wgan-result.jpg)

The group trained WGAN-GP on **50,000 CelebA faces** for 50 epochs, with the same noise at each epoch.

## CGAN: giving the generator an order

![Conditioning on a label in the generator and the critic](figures/gan-cgan.jpg)

A **Conditional GAN** adds a label (for example, *blond* or *not blond*) as an extra input to both networks:

- **Generator:** the one-hot label is concatenated to the noise vector.
- **Critic:** the label is repeated over the image as extra channels.

It is just one more input, so it works on top of any GAN. In the book it is built on top of WGAN-GP.

![Same noise, different label](figures/gan-cgan-result.jpg)

After 30 epochs in the group's run, each column uses the same noise and only the label changes: the hair color changes, and little else does.

## Summary

![DCGAN + WGAN-GP + CGAN](figures/gan-summary.jpg)

| Architecture | What it adds | Gain |
|---|---|---|
| DCGAN | The adversarial game | Generates new images |
| WGAN-GP | A free score with a slope limit instead of a probability | The loss follows quality; more stable training |
| CGAN | A label as an extra input to both networks | You choose what to generate |

> **In the demo:** the [GAN lab](../demos/gan-lab.md) trains a small GAN live in the browser on 2D points: watch the four phases of alternating training, make the discriminator dominate or the generator collapse onto a few modes, switch to Wasserstein + gradient penalty, and condition the generator on a label.
