# FedLung-Shield

Privacy-preserving pneumonia detection from chest X-rays using Federated Learning (FedAvg, FedProx) and Differential Privacy, implemented in PyTorch.

## Problem
Hospitals cannot freely share patient data because of privacy laws (such as India's DPDP Act), but one hospital's data is often too small to train a reliable model. This project trains one shared model across 5 simulated hospitals. Only model weights are shared, never X-rays.

## Dataset
Chest X-Ray Images (Pneumonia), Kaggle (Paul Mooney): 5,856 images, NORMAL vs PNEUMONIA. I created my own 90/10 train/validation split (the official validation folder has only 16 images) and kept the official test set (624 images) untouched for final results. The training set was split into 5 simulated hospitals, either IID (random) or non-IID (Dirichlet, alpha = 0.5).

## Method
- Model: ResNet-18 (ImageNet pretrained), 2-class output
- FedAvg implemented from scratch (weights averaged by hospital dataset size), 10 rounds, 1 local epoch
- FedProx implemented from scratch (proximal term added to the local loss), mu = 0.01 and 0.1
- Differential privacy with Opacus (BatchNorm replaced with GroupNorm), epsilon = 1, 5, 10, delta = 1e-5
- Loss-based membership inference attack

## Results (test AUC)
AUC is the main metric. Accuracy is unreliable on this test set (see Limitations).

![Main results](main_results.png)

| Experiment | Test AUC |
|---|---|
| Local-only (average of 5 hospitals, IID) | 0.933 |
| FedAvg, IID hospitals | 0.967 |
| Centralized (all data pooled) | 0.968 |
| FedAvg, non-IID (mean of 3 seeds) | 0.891 (0.922, 0.923, 0.829) |
| FedProx mu=0.1, non-IID (mean of 3 seeds) | 0.952 (0.951, 0.967, 0.938) |

**Findings**
1. Federated learning on IID hospitals (AUC 0.967) matched centralized training (0.968) and beat the local-only average (0.933), without sharing any images.
2. Non-IID data hurt FedAvg: AUC dropped to 0.891 on average and was unstable across seeds (0.829 to 0.923).
3. FedProx beat FedAvg in all 3 non-IID runs and was more stable (0.938 to 0.967).

### Privacy cost (centralized training with DP)
![Privacy cost](privacy_cost.png)

| Model | Test AUC |
|---|---|
| Control (GroupNorm, no DP) | 0.941 |
| DP, epsilon = 10 | 0.921 |
| DP, epsilon = 5 | 0.903 |
| DP, epsilon = 1 | 0.883 |

Stronger privacy (smaller epsilon) lowered AUC steadily. Part of the drop from the centralized model (0.968) comes from replacing BatchNorm with GroupNorm, so the fair comparison is against the 0.941 control. The y-axis of the plot does not start at zero.

### Membership inference attack
| Model | Attack AUC (0.5 = guessing) |
|---|---|
| No DP | 0.504 |
| DP, epsilon = 10 | 0.486 |
| DP, epsilon = 1 | 0.501 |

The simple loss-based attack could not tell training images from unseen ones, even without DP. So I cannot claim that DP reduced leakage in this setup, because there was no measurable leakage to reduce.

## Limitations
- The official test set looks different from the training data. Models label almost everything as pneumonia at the default threshold (recall near 1.0, low accuracy), so accuracy and F1 are unreliable. I report AUC instead.
- Validation scores (about 0.99 AUC) overstate real performance. The dataset has several X-rays per patient, so the same patient can appear in train and validation.
- Local-only baselines were trained on the IID split only.
- DP was applied to centralized training, not inside federated rounds. The epsilon = 1 run used batch size 32, while epsilon = 5 and 10 used 64.
- FedProx results use only 3 seeds, and each seed also changes the hospital split. Differences between mu = 0.01 and 0.1 are within noise.
- The membership inference attack was weak. Stronger attacks (shadow models) are future work.

## Future work
DP inside federated rounds, stronger membership inference attacks, more seeds, patient-level data splits, and a real multi-machine deployment with Flower.

## Tech stack
Python, PyTorch, torchvision, scikit-learn, Opacus, Google Colab (T4 GPU)

## Repository contents
Notebooks with the full code, result files (`*_results.json`) and graphs.
