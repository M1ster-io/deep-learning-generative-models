# Deep Learning: generative models and sequence-to-sequence LSTMs

PyTorch projects from the MSc course *Introduction to Deep Learning* (Statistics & Data Science, Leiden University, 2026).
The full write-up with all experiments is in [`report/report_assignment2.pdf`](report/report_assignment2.pdf).

## 1. CAE, VAE and GAN on medical images (PathMNIST)

I trained a convolutional autoencoder (CAE), a variational autoencoder (VAE) and a GAN on
[PathMNIST](https://medmnist.com), 64x64 RGB images of colon tissue (89,996 training images, 9 tissue types).
From a baseline I ran 17 experiments, each changing one hyperparameter (latent size, beta, learning rate, Adam beta1).

| CAE reconstructions | VAE samples | GAN samples (best setting, 30 epochs) |
|---|---|---|
| ![](task1_generative_models/results/fig_cae.png) | ![](task1_generative_models/results/fig_vae.png) | ![](task1_generative_models/results/GAN_lr_1e-3_long_samples.png) |

**Findings**
- The **CAE** reconstructs best (latent size 512 gives the sharpest images), but cannot generate new images because its latent space has gaps.
- The **VAE** generates new images with a smooth latent space (see the interpolations), but its images are blurry. **Beta** matters most, as it trades off reconstruction quality against a regular latent space.
- The **GAN** gives the sharpest, most tissue-like images but is by far the hardest to train. The baseline showed partial mode collapse, and Adam beta1 = 0.9 collapsed completely. A learning rate of 0.001 worked best, and 30 epochs of training improved the samples clearly.

Code: [`task1_generative_models/task1_cae_vae_gan.py`](task1_generative_models/task1_cae_vae_gan.py) (also as notebook).

## 2. Encoder-decoder LSTMs that learn arithmetic

Encoder-decoder LSTMs learn to add and subtract two numbers, with text or handwritten MNIST digits as input and output
(text-to-text, image-to-text and text-to-image). Every sum occurs only once, so the test set measures whether a model
learned the rules of arithmetic or just memorised the training sums.

| Model | Train data | Test sequence accuracy |
|---|---|---|
| Text-to-text, 1 LSTM layer | 50% | 79.7% |
| Text-to-text, 2 LSTM layers | 25% | 83.5% |
| Text-to-text, 1 LSTM layer | 10% | 36.0% (train 99.6%, mostly memorising) |
| Image-to-text, 1 LSTM layer | 50% | 46.7% |

With less training data the gap between train and test accuracy grows, a clear sign of memorisation.
The image-to-text model has to read handwritten digits and calculate at the same time, so one misread digit makes the whole answer wrong.

![Text-to-image samples](task2_seq2seq_arithmetic/results/Text2Img_samples.png)

Code: [`task2_seq2seq_arithmetic/task2_lstm_arithmetic.py`](task2_seq2seq_arithmetic/task2_lstm_arithmetic.py) (also as notebook).

## How to run

```bash
pip install -r requirements.txt
python task1_generative_models/task1_cae_vae_gan.py
python task2_seq2seq_arithmetic/task2_lstm_arithmetic.py
```

The scripts were developed in Google Colab (GPU). PathMNIST is downloaded automatically with the `medmnist` package,
and MNIST with `torchvision`. Results are written to `results_task1/` and `results_task2/`.

## Tools

Python, PyTorch, NumPy, pandas, matplotlib, scikit-learn, OpenCV, Quarto.

## Author

Teun Hooft, MSc Statistics & Data Science, Leiden University. [LinkedIn](https://www.linkedin.com/in/teunhooft/)
