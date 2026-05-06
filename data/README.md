# Data

## Audio files

| File | Description | Sample rate | Duration |
|------|-------------|-------------|----------|
| `clean.wav` | Clean speech reference signal | 16 kHz | 1.74 s |
| `noisy.wav` | Noisy speech signal (speech + additive noise) | 16 kHz | 1.74 s |

These files are excerpts from the **VoiceBank corpus**, a widely used benchmark for monaural speech enhancement.

## Citation

> Valentini-Botinhao, C. (2017).
> *Noisy Speech Database for Training Speech Enhancement Algorithms and TTS Models.*
> University of Edinburgh. Centre for Speech Technology Research.
> DOI: [10.7488/ds/2117](https://doi.org/10.7488/ds/2117)

## Usage in this project

These audio files are used in **Experiment 2** (Section 5.2 of the paper) to simulate a realistic hearing aid tuning scenario. The PESQ (Perceptual Evaluation of Speech Quality) metric is computed between the clean reference and the output of a noise-reduction algorithm parameterized by the agent's proposed settings.
