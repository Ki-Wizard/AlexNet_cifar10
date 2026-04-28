# AlexNet CIFAR-10 Overfitting Experiment

TensorFlow/Keras implementation for comparing a CIFAR-10 AlexNet-style baseline
against a regularized improved model.

## Setup

Use Python 3.12 for TensorFlow compatibility.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `py -3.12` is not available, install Python 3.12 first, then create the
virtual environment from VSCode or PowerShell.

Check that the active pip belongs to this project:

```powershell
python -m pip --version
```

The printed path should include `AlexNet_cifar10\.venv`.

## Run

Quick smoke test. This uses only a small subset of CIFAR-10 so you can check
that the code, TensorFlow install, and result saving work quickly. Do not use
these limited results as the final report numbers.

```powershell
python train.py --model baseline --epochs 1 --train-limit 1024 --validation-size 512 --test-limit 512
python train.py --model improved --epochs 1 --train-limit 1024 --validation-size 512 --test-limit 512 --augment-copies 1
```

Normal run. This uses the full training/test data split, except for the 5,000
validation samples held out from the CIFAR-10 training set.

```powershell
python train.py --model baseline --epochs 3
python train.py --model improved --epochs 3
```

Final experiment for report-quality curves:

```powershell
python train.py --model baseline --epochs 40
python train.py --model improved --epochs 40
```

Outputs are written under `results/`.

## Final reported results

The completed 40-epoch experiment numbers used in `report.md` are:

| Model | Epochs ran | Test accuracy | Best validation accuracy | Overfitting gap |
|---|---:|---:|---:|---:|
| Baseline | 40 | 73.58% | 74.14% | 25.09%p |
| Improved | 39 | 86.66% | 87.58% | 12.62%p |

The final run artifacts are:

- Baseline: `results/baseline_20260427_232634`
- Improved: `results/improved_20260428_013219`

On native Windows, TensorFlow 2.11+ runs on CPU only. Full 40-epoch experiments
can take a long time, so use the smoke-test commands first. For faster final
training, run the same project in WSL2 or Google Colab with GPU enabled.
