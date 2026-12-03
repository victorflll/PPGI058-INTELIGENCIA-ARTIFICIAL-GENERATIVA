# GAN lab: generator vs. discriminator

An interactive lab built by the group for [Ch. 4 · Generative adversarial networks](../theory/04-generative-adversarial-networks.md). A small GAN **really trains in your browser** on 2D points: you can watch the generator and the discriminator take turns, see training fail, and compare the DCGAN, WGAN-GP and CGAN recipes.

The interface is in Portuguese. Keyboard shortcuts: **Space** plays or pauses, **→** advances one phase, **R** restarts with new weights.

<iframe src="content/generative-deep-learning/demos/gan-lab.html" title="GAN lab: generator vs. discriminator" loading="lazy" style="width:100%;height:1150px;border:1px solid var(--hair-2);border-radius:var(--radius-sm);background:var(--bg-2);"></iframe>

<p><a href="content/generative-deep-learning/demos/gan-lab.html" target="_blank" rel="noopener">Open the lab in a new tab</a> (recommended for full screen).</p>

## How to read the plot

| Element | Meaning |
|---|---|
| Blue points | Samples of the real data; they never move |
| Colored points | Generator outputs `G(z)`; each color is one fixed noise vector `z`, so a point only moves when the generator learns |
| Background | The discriminator's opinion: blue = "looks real", pink = "looks fake" |
| Arrows | Where the discriminator pushes each fake to get a higher score: the learning signal the generator receives |
| Trail | Each fake point's recent path, showing where it is heading |

Each training iteration has **4 phases**, shown one by one at speeds 1 and 2: the generator creates, the discriminator scores, the discriminator learns (only the background changes), the generator learns (only the points move).

## The guided tour

| # | Step | What it shows |
|---|---|---|
| 1 | The game | Generator vs. discriminator on a single Gaussian |
| 2 | Alternating training | Only one network changes at a time; the targets each network chases |
| 3 | Several modes | An 8-mode ring: the generator must cover every cluster |
| 4 | D dominates | A discriminator that is too strong leaves the generator without a useful signal; try the book's remedy button |
| 5 | Mode collapse | A weak discriminator lets the generator cover only a few modes |
| 6 | Misleading loss | The losses stay near fixed values while the quality changes |
| 7 | Wasserstein + GP | The critic (no sigmoid, labels 1 and −1), the gradient penalty at interpolated points `x̂`, 5 critic steps per generator step |
| 8 | Conditional GAN | A one-hot label is fed to both networks; switching `c = 0 / 1` with the same `z` moves the points from one moon to the other |

Outside the tour you can choose the dataset (Gaussian, 8-mode ring, 5 × 5 grid, two moons, double spiral), the loss (BCE or Wasserstein + GP), the CGAN switch, `k` (discriminator updates per generator update), both learning rates and label smoothing. A panel compares the book's convolutional architectures with the lab's dense networks, and the footer shows live losses, discriminator accuracy, precision, coverage and a DCGAN × WGAN-GP × CGAN comparison table.

> **Note:** nothing here is simulated: the networks (2 hidden layers of 64 units with LeakyReLU, Adam, batches of 128) are trained in plain JavaScript. The book uses convolutional networks on 64 × 64 images; precision and coverage are metrics of this lab, not of the book, which evaluates by looking at the images. References such as `[L p.104]` point to pages of chapter 4.
