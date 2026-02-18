```markdown
# Representation Localization of Conditioning Signals in Diffusion Models for Music Emotion Generation

Research prototype investigating how conditioning signals are represented, localized, and linearly decodable inside conditional diffusion models trained for symbolic music emotion generation.

This project provides an empirical study of **representation formation mechanisms** in conditional diffusion models using controlled probing and causal intervention.

---

## Abstract

Conditional diffusion models rely on external conditioning signals to guide generation, yet it remains unclear how and where this information is internally represented.

This work performs layer-wise representation probing and causal intervention to analyze the localization and stability of conditioning signals in diffusion models trained for symbolic music emotion generation.

We demonstrate that conditioning information emerges hierarchically in deeper layers, remains stable across diffusion timesteps, and is primarily driven by explicit conditioning injection rather than inference from musical content.

---

## Research Objective

This study investigates:

**Where and how conditioning information is represented inside diffusion models.**

Key questions:

- At which network layers does class information emerge?
- How stable is conditioning information across diffusion timesteps?
- Is class decodability driven by conditioning input or content inference?

---

## Method Overview

We train a conditional DDPM on piano-roll representations derived from the EMOPIA MIDI emotion dataset and analyze internal representations using linear probing.

Pipeline:

MIDI → piano-roll preprocessing  
→ conditional diffusion training  
→ intermediate feature extraction  
→ layer-wise linear probing  
→ causal conditioning ablation  

---

## Model Architecture

- DDPM forward noise process  
- U-Net backbone  
- sinusoidal timestep embedding  
- learned class embedding  
- conditioning injected into intermediate feature maps  

---

## Representation Probing Protocol

Hidden features extracted from:

| Layer | Description |
|---|---|
| down1 | shallow encoder |
| down2 | mid encoder |
| mid | bottleneck |

Across diffusion timesteps:

t = 10  
t = 50  
t = 90  

For each (layer, timestep):

1. freeze model  
2. extract feature tensor  
3. flatten features  
4. train linear classifier  
5. evaluate classification accuracy  

Metric: classification accuracy

---

## Causal Intervention

To distinguish **conditioning signal vs musical content**:

Feature extraction is repeated while forcing a constant class label during conditioning.

Interpretation:

- accuracy collapse → conditioning-driven representation  
- accuracy preserved → content-inferred representation  

---

## Main Findings

### 1. Hierarchical Localization of Conditioning Information

- shallow features ≈ random accuracy  
- mid and deep features linearly separable  
- conditioning information concentrates in deeper layers  

### 2. Temporal Stability Across Diffusion Process

Class decodability remains stable across multiple noise levels.

conditioning information persists throughout the denoising trajectory.

### 3. Causal Origin of Decodability

Fixing conditioning during feature extraction reduces probe accuracy to near random.

decodability primarily arises from explicit conditioning injection rather than emotion inference from musical structure.

---

## Example Result

Linear probe accuracy heatmap

rows → network layers  
columns → diffusion timesteps  

Output:

outputs/figures/probe_heatmap.png

---

## Dataset

EMOPIA symbolic music emotion dataset:

- emotion-labeled MIDI music  
- 4 emotion quadrants  
- fixed-size piano-roll representation  

Dataset NOT included.

Download and place under:

data/EMOPIA/EMOPIA_1.0/

Preprocess:

python -m src.emopia_prepare

---

## Project Structure

src/
    train.py
    sample.py
    extract_repr.py
    probe.py
    diffusion.py
    unet.py
    emopia_prepare.py

data/
outputs/
README.md

---

## Installation

conda create -n musicdiff python=3.10  
conda activate musicdiff  

pip install torch torchvision  
pip install numpy matplotlib scikit-learn tqdm pyyaml  

---

## Training

python -m src.train

---

## Sampling

python -m src.sample

---

## Representation Extraction

python -m src.extract_repr

---

## Linear Probing

python -m src.probe

---

## Reproducibility Notes

- fixed piano-roll resolution  
- logistic regression probe  
- flattened features  
- full dataset evaluation  
- no probe fine-tuning  

---

## Research Contribution

- empirical localization of conditioning representations  
- probing framework for diffusion models  
- causal validation separating conditioning vs content  
- reproducible analysis pipeline  

---

## Limitations

- single architecture  
- single dataset  
- discrete class conditioning  
- linear probe only  

---

## Future Work

- cross-architecture comparison  
- mutual information estimation  
- attention attribution  
- classifier-free guidance probing  
- text-conditioned diffusion  

---

## Citation

@misc{wang2026diffusionrepr,
  title={Representation Localization of Conditioning Signals in Diffusion Models},
  author={Ruyi Wang},
  year={2026}
}

---

## License

MIT License
```
