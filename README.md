# Representation Localization of Conditioning Signals in Diffusion Models for Music Emotion Generation

This repository contains a research prototype investigating **how conditioning signals are represented and linearly decodable inside conditional diffusion models** trained for music emotion generation.

The study is conducted on the **EMOPIA MIDI emotion dataset**, using a conditional DDPM with a U-Net backbone and layer-wise representation probing.

---

## Research Question

Where and how are conditioning signals represented inside diffusion models?

Specifically:

- At which network layers does class information emerge?
- How stable is conditioning information across diffusion timesteps?
- Is decodability driven by conditioning input or content inference?

---

## Method Overview

We train a conditional diffusion model on piano-roll representations derived from the EMOPIA dataset.

The pipeline includes:

1. MIDI → piano-roll preprocessing
2. Conditional DDPM training
3. Intermediate representation extraction
4. Linear probing across layers and timesteps
5. Controlled ablation experiments

---

## Model Architecture

- DDPM noise process
- U-Net backbone
- timestep embedding
- class conditioning embedding
- conditioning injected into intermediate layers

---

## Representation Analysis

We extract hidden features from:

- down1 (shallow layer)
- down2 (mid encoder)
- mid (bottleneck)

Across diffusion steps:

- t = 10
- t = 50
- t = 90

Linear classifiers are trained to predict emotion labels from these features.

---

## Key Findings

### 1. Hierarchical Localization of Conditioning Information

- Shallow features contain near-random class information
- Mid and deep features are highly linearly separable
- Conditioning information becomes dominant in deeper layers

---

### 2. Stability Across Noise Levels

Class decodability remains stable across multiple diffusion timesteps.

This suggests conditioning information is persistently encoded throughout the denoising trajectory.

---

### 3. Causal Ablation: Conditioning vs Content

When conditioning is fixed to a constant label during feature extraction:

- Linear probe accuracy drops to near random

This demonstrates:

> Decodability primarily arises from explicit conditioning injection rather than emotion inference from musical content.

---

## Results

### Linear probe accuracy heatmap

![Probe heatmap](docs/images/probe_heatmap.png)

*Linear probe accuracy across layers and noise levels. Conditioning information emerges in mid and deep representations and remains stable across diffusion timesteps.*

---

## Dataset

We use the **EMOPIA** dataset:

- emotion-labeled MIDI music
- 4 emotion quadrants
- converted to fixed-size piano-roll representation

Dataset is **not included** in this repository.

Download from official source and place under:

