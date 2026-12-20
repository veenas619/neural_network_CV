# Confidence and Reliability of a Neural Network
 
**Does a digit-recognizing neural network's confidence keep up with its accuracy as its inputs get worse?**
 
A three-layer neural network built from scratch in NumPy, tested on digits degraded by Gaussian noise, blur and occlusion. Final project for Stanford's *Probability for AI* (PAI).
 
**Author:** Veena Shastri
 
<img width="1920" height="1080" alt="2" src="https://github.com/user-attachments/assets/ac098a44-6edc-4c3d-90b2-2e476799f5d9" />

 
## Summary
 
- Confidence falls as image quality drops, but **more slowly than accuracy**, so the network becomes overconfident.
- On the locked test set, accuracy fell from about 0.96 (clean) to 0.69 at noise σ = 1.0, while mean confidence only fell to 0.85.
- The network is **less confident when it is wrong** (0.83) than when it is right (0.98), but still about 83% sure of its wrong answers.
- Random occlusion hurt most of the 11 corruption types (accuracy 0.84, gap 0.107).
 
## Probability model
 
- Each test prediction is right or wrong, a **Bernoulli trial**. The number correct out of *n* images is **binomial(n, p)**, and the maximum-likelihood estimate of p is k/n. Uncertainty is reported with 95% **Wilson intervals**.
- Noise added to each pixel is drawn from **Normal(0, σ²)** and the result is clipped to [0, 1].
- Each neuron is a sigmoid of a weighted sum plus a bias (logistic regression); the output layer uses **softmax** over the 10 digits.
- The network is trained by **gradient ascent on the log-likelihood** (maximum likelihood); the hidden layer is updated by backpropagation.
- **Calibration** means stated confidence matches how often the network is actually right. The *gap* is |mean confidence − accuracy|.
 
## Model
 
784 inputs → 64 hidden neurons (sigmoid) → 10 outputs (softmax).
Parameters: 784×64 + 64 = 50,240 (hidden) and 64×10 + 10 = 650 (output), 50,890 in total.
Learning rate 0.25, 75,000 rounds, weights initialised with small random normal values. Final training log-likelihood ≈ −0.00024.
 
## Data
 
`digits_degradation_grouped-v2.csv` (not included in this repo because of its size, about 8.5 MB):
 
- 3,500 images, 28×28 grayscale, pixel values 0 to 255, digits 0 to 9 balanced
- 1,300 clean images (130 per digit): [describe the source of the clean digits]
- 11 corruption types, 200 images each: Gaussian blur, motion blur, defocus blur, box blur, pixelation, Gaussian noise, salt and pepper, speckle, Poisson noise, uniform quantization, random occlusion. Each type has one fixed strength. The corrupted versions were generated with Gemini.
 
**How it was used**
 
- The network was trained on **clean images only**. Corrupted images were never used for training.
- Clean images: 390 locked test (30%), 15% for validation and 55% for training.
- Each corruption type: 100 images for exploring and 100 locked for the final test (seed 42).
- The Gaussian-noise sweep is generated in code (noise.py), not taken from the file.
 
## Results (locked test set)
 
**Gaussian noise sweep** (390 images, accuracy shown with 95% Wilson range)
 
| σ | Accuracy | Mean confidence | Gap |
|---|---|---|---|
| 0.5 | 0.915 (0.884–0.939) | 0.951 | 0.036 |
| 0.75 | 0.813 (0.771–0.848) | 0.907 | 0.094 |
| 1.0 | 0.692 (0.645–0.736) | 0.848 | 0.156 |
 
**By corruption type** (100 images each, clean 390)
 
| Type | Accuracy | Mean confidence | Gap |
|---|---|---|---|
| Clean | 0.967 | 0.983 | 0.016 |
| Gaussian blur | 0.960 | 0.986 | 0.026 |
| Motion blur | 0.980 | 0.992 | 0.012 |
| Defocus blur | 0.950 | 0.978 | 0.028 |
| Box blur | 0.900 | 0.966 | 0.066 |
| Pixelation | 0.960 | 0.984 | 0.024 |
| Gaussian noise | 0.950 | 0.976 | 0.026 |
| Salt and pepper | 0.900 | 0.955 | 0.055 |
| Speckle | 0.950 | 0.961 | 0.011 |
| Poisson noise | 0.900 | 0.972 | 0.072 |
| Uniform quantization | 0.900 | 0.976 | 0.076 |
| Random occlusion | 0.840 | 0.947 | 0.107 |
 
Confidence lies above the whole accuracy range for 5 of the 11 types (box blur, salt and pepper, Poisson, uniform quantization, occlusion).
 
**Confidence on right vs. wrong answers** (1,490 held-out images: 390 clean + 1,100 corrupted)
 
| Confidence when right | Confidence when wrong | P(right ranked above wrong) | Wrong answers |
|---|---|---|---|
| 0.984 | 0.834 | 0.927 | 94 |
 
 
## Limitations and what did not work
 
- Only 100 images per corruption type, so most differences between types are within chance.
- Each corruption has one fixed strength, so the type comparison does not show change with strength. Only Gaussian noise was swept across strengths.
- Two training runs (different numbers of rounds) gave the same pattern, but variation across random starts was not studied.
- I did not test whether training longer changes overconfidence, or why the network is overconfident.
- The test set was looked at in early runs, before a validation set was added, and two models were evaluated on it.
- A first dataset with very small digits was dropped.
