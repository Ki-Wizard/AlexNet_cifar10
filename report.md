# AlexNet을 CIFAR-10에 적용한 과적합 관찰 및 개선 실습

## 1. 실험 목적

이 실험의 목적은 대표적인 CNN 구조인 AlexNet 계열 모델을 CIFAR-10 이미지 분류 문제에 적용하고, 작은 이미지 데이터셋에서 발생하는 과적합을 관찰한 뒤 정규화 기법을 통해 성능 변화를 비교하는 것이다.

AlexNet은 원래 ImageNet 규모의 고해상도 이미지 분류를 위해 제안된 모델이다. CIFAR-10은 32x32 크기의 RGB 이미지 60,000장으로 구성되어 있어 원본 AlexNet을 그대로 적용하기에는 입력 크기와 데이터 규모가 작다. 따라서 본 실습에서는 AlexNet의 핵심 구조인 5개의 convolution layer와 classifier 구조를 유지하되, CIFAR-10에 맞게 필터와 dense layer 크기를 축소한 모델을 사용하였다.

비교 대상은 다음 두 가지이다.

- Baseline AlexNet: 과적합을 관찰하기 위해 강한 정규화 없이 구성한 모델
- Improved AlexNet: 데이터 증강, Batch Normalization, Dropout, L2 regularization, EarlyStopping, ReduceLROnPlateau를 적용한 개선 모델

## 2. 실험 환경

- 언어: Python
- 프레임워크: TensorFlow/Keras
- 데이터셋: CIFAR-10
- 실행 환경: VSCode, local virtual environment
- 권장 Python 버전: 3.12
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 128
- Validation set: CIFAR-10 train set 중 5,000장
- Test set: CIFAR-10 test set 10,000장

실행 명령은 다음과 같다.

```bash
python train.py --model baseline --epochs 40
python train.py --model improved --epochs 40
```

실험 결과는 `results/` 아래에 저장되며, 최종 보고서에는 다음 실행 결과를 사용하였다.

- Baseline: `results/baseline_20260427_232634`
- Improved: `results/improved_20260428_013219`

## 3. Baseline 모델

Baseline 모델은 CIFAR-10 입력 크기에 맞춘 compact AlexNet 구조이다.

- 입력: 32x32x3
- 출력: 10-class softmax
- 구조: 5 convolutional layers + 3 dense/classifier layers
- 활성화 함수: ReLU
- 정규화 기법: 적용하지 않음
- 데이터 증강: 적용하지 않음

Baseline 모델은 convolution layer 이후 1024, 512 크기의 dense layer를 사용한다. 정규화와 데이터 증강을 의도적으로 제외했기 때문에 train accuracy는 빠르게 상승하지만 validation/test accuracy와의 차이가 커지는 과적합 양상을 확인하기 적합하다.

## 4. Improved 모델

Improved 모델은 baseline 구조를 기반으로 과적합을 줄이기 위한 기법을 추가한 모델이다.

- 데이터 증강: horizontal flip, translation, rotation, zoom
- Batch Normalization: convolution layer와 dense layer 뒤에 적용
- Dropout: classifier의 dense layer 뒤에 적용
- L2 regularization: convolution/dense layer의 weight에 적용
- EarlyStopping: validation accuracy가 개선되지 않으면 학습 중단 및 best weight 복원
- ReduceLROnPlateau: validation loss 개선이 멈추면 learning rate 감소

Improved 모델에서는 offline augmentation을 1회 적용하여 train sample 수가 45,000장에서 90,000장으로 늘어났다. 이를 통해 모델이 원본 train set에만 과도하게 맞춰지는 것을 완화하고, validation/test set에 대한 일반화 성능을 높이는 것을 목표로 하였다.

## 5. 실험 결과

최종 수치는 `results/summary.csv`와 각 실행 폴더의 `metrics.json`을 기준으로 정리하였다.

| 모델 | Epochs Ran | Train Accuracy | Validation Accuracy | Best Validation Accuracy | Best Epoch | Test Accuracy | Test Loss | Overfitting Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline AlexNet | 40 | 98.59% | 73.50% | 74.14% | 38 | 73.58% | 2.0420 | 25.09%p |
| Improved AlexNet | 39 | 100.00% | 87.38% | 87.58% | 31 | 86.66% | 1.0033 | 12.62%p |

학습 곡선 이미지는 다음 파일에서 확인할 수 있다.

- Baseline: `results/baseline_20260427_232634/learning_curves.png`
- Improved: `results/improved_20260428_013219/learning_curves.png`

## 6. 결과 해석

Baseline 모델은 최종 train accuracy가 98.59%까지 상승했지만 validation accuracy는 73.50%, test accuracy는 73.58%에 머물렀다. Overfitting gap은 25.09%p로 크게 나타났으며, 이는 모델이 train set에 매우 강하게 적응했지만 unseen data에 대한 일반화 성능은 제한적이었다는 의미이다.

Improved 모델은 test accuracy가 86.66%로 baseline보다 13.08%p 높았다. Validation accuracy도 87.38%로 상승했고, best validation accuracy는 31번째 epoch에서 87.58%를 기록했다. Overfitting gap은 12.62%p로 baseline보다 12.47%p 감소하였다.

흥미로운 점은 improved 모델의 final train accuracy가 100.00%로 높게 나타났다는 점이다. 하지만 validation/test accuracy도 함께 크게 향상되었고 test loss도 baseline의 2.0420에서 1.0033으로 낮아졌다. 따라서 단순히 train set을 더 외운 것이 아니라, 데이터 증강과 정규화 기법이 일반화 성능 개선에 효과적으로 작용했다고 해석할 수 있다.

## 7. 결론

CIFAR-10처럼 ImageNet보다 훨씬 작은 데이터셋에 AlexNet 계열 모델을 적용하면, 정규화 없이 학습할 경우 train accuracy와 validation/test accuracy 사이의 차이가 크게 벌어지는 과적합이 발생한다.

이번 실험에서는 baseline 모델이 73.58%의 test accuracy를 기록한 반면, 개선 모델은 86.66%의 test accuracy를 기록하였다. 데이터 증강, Batch Normalization, Dropout, L2 regularization, EarlyStopping, ReduceLROnPlateau를 함께 적용한 결과 test accuracy는 13.08%p 향상되었고 overfitting gap은 25.09%p에서 12.62%p로 감소하였다.

따라서 CIFAR-10 환경에서 AlexNet 구조를 활용할 때는 모델 구조 자체뿐 아니라 데이터 증강과 정규화 전략을 함께 설계하는 것이 일반화 성능 향상에 중요하다는 결론을 얻을 수 있다.
