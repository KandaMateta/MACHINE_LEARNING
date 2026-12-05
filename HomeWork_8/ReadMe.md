# Homework 8 – CNN and ResNet-10 on CIFAR-10

This homework compares two CNN architectures and four ResNet-10 configurations on the 10-class CIFAR-10 dataset. Each model was trained for 300 epochs. The final test accuracy is measured at epoch 300, not at the best validation epoch.

## Dataset and training

- 45,000 training, 5,000 validation and 10,000 testing images; seed 42.
- RGB input: 3 × 32 × 32; CIFAR-10 channel normalization.
- Batch size 128, Adam, cross-entropy loss.
- CNN learning rate 0.001; ResNet learning rate 0.0001.
- CNN-A: two convolution/Tanh/pooling stages; CNN-B adds a third stage.
- ResNet-10: 32 channels, 10 residual blocks with skip connections.
- Regularization: weight decay 0.001, spatial dropout 0.3, and batch normalization, in separate runs.

## Final results

| Model | Train loss | Test accuracy | Test loss | Time (min) | Parameters |
|---|---:|---:|---:|---:|---:|
| CNN-A | 0.39879 | 57.90% | 1.95048 | 60.54 | 18,354 |
| CNN-B | 0.83972 | 64.94% | 1.00438 | 64.13 | 4,310 |
| ResNet baseline | 0.00092 | 72.65% | 3.18988 | 74.39 | 158,954 |
| ResNet weight decay | 0.00450 | 72.93% | 2.58778 | 82.93 | 158,954 |
| ResNet dropout | 0.38048 | 69.85% | 0.95371 | 99.63 | 158,954 |
| ResNet batch normalization | 0.00339 | 76.43% | 1.78841 | 82.65 | 159,658 |

CNN-B improved accuracy and reduced parameter count versus CNN-A. Batch normalization achieved the highest final test accuracy. Dropout reduced test loss most but did not improve accuracy relative to the ResNet baseline. Overfitting was visible in the training and validation curves.

## Running the notebook

Open `Homework_8_Commented.ipynb` in Colab. The notebook is organized by assignment question; original recorded outputs are retained. It requires PyTorch, torchvision, NumPy, pandas and Matplotlib. To use local Jupyter instead, set `USE_DRIVE = False`.

The default `ALLOW_TRAINING = False` prevents expensive accidental training. Put trusted saved checkpoints in `HW8_Checkpoints` under My Drive (or the local working directory):

```text
HW8_Checkpoints/
  HW8_CNN_A.pth
  HW8_CNN_B.pth
  resnet_baseline_resumed.pth
  resnet_weight_decay.pth
  resnet_dropout.pth
  resnet_batch_norm.pth
```

The CNN files may also be placed in My Drive or the working directory. ResNet checkpoints remain on the original Google Drive and are not included in this notebook. To train missing models or resume incomplete checkpoints, set `ALLOW_TRAINING = True`. If only the original partial baseline checkpoint `resnet_baseline.pth` exists, the notebook copies it to the resumed filename before continuing. ResNet progress is saved every ten epochs. Do not use untrusted checkpoint files.

Colab disconnected during the baseline at epoch 190; the model, optimizer, and history were restored and training resumed. Original and resumed data loader worker settings differed, and runtime conditions were not controlled. The cleaned notebook is syntax-checked but has not been rerun end to end. Retraining from scratch may produce different results.

## Source

[Homework 8 course repository](https://github.com/KandaMateta/MACHINE_LEARNING/tree/main/HomeWork_8)

