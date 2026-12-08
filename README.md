# MOVS · A versatile meta-optical vision sensor for efficient perception

MOVS uses a single passive metasurface to extract nine feature maps in one shot. The metasurface multiplexes vortex-phase and directional phase-step kernels for optical convolution before photodetection. A lightweight digital backend uses these maps for image classification, video-based human action recognition, and noise-robust imaging.

This repository contains Python code for optical feature modeling and the digital backend, along with scripts for working with precomputed feature maps. The feature-map evaluation below runs on a CPU and uses stored optical measurements as input.

## Results reported in the manuscript

| Task | Dataset | Experimental accuracy |
| --- | --- | ---: |
| Handwritten digit classification | MNIST | 97.1% |
| Fashion item classification | Fashion-MNIST | 86.25% |
| Video-based human action recognition | Weizmann, five actions | 94.5% |

The manuscript also reports an estimated equivalent computing speed of **20.69 TOPS** and energy efficiency of **4.32 TOPS/W** for classification. These are system estimates based on the optical equivalent operation count, inference time, and energy per inference.

## Setup

Run the commands from the directory containing this README. In a Python virtual environment, install the dependencies for the core scripts.

```sh
python -m pip install torch torchvision numpy scipy matplotlib scikit-learn scikit-image
```

## Evaluate stored experimental feature maps

Place the preprocessed test tensors and matching checkpoints at the paths below. The `.pt` files contain `obj`, `label`, `sim_encode`, and `exp_encode`. The evaluation uses `exp_encode` and `label`. Downloading the original MNIST or Weizmann dataset does not provide the experimentally captured maps used here.

| Task | Preprocessed test tensors | Checkpoint |
| --- | --- | --- |
| MNIST | `MNIST_data/test_hybrid.pt` | `model_pth/MOVP_exp_best_model.pth` |
| Weizmann | `weizmann_video/test_1000video_final.pt` | `weizmann_video/result_exp_video.pth` |

Save the following example as `evaluate_local.py` in the same directory as this README, then run `python evaluate_local.py`. It evaluates the two checkpoints in batches and prints their accuracy on the corresponding feature maps.

```python
import torch

from model.digital_classify import classifier_MOVP
from weizmann_video.video_model.digital_classify import ClassifierMOVPFast


def evaluate(name, model, test_path, checkpoint_path):
    data = torch.load(test_path, map_location="cpu", weights_only=True)
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    features = data["exp_encode"]
    labels = data["label"].reshape(-1)
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(labels), 64):
            batch = slice(start, start + 64)
            predicted = model(features[batch].float()).argmax(dim=1)
            correct += (predicted == labels[batch]).sum().item()

    print(f"{name}: {correct}/{len(labels)} ({correct / len(labels):.2%})")


evaluate(
    "MNIST",
    classifier_MOVP(size_img=9 * 14 * 14, num_class=10),
    "MNIST_data/test_hybrid.pt",
    "model_pth/MOVP_exp_best_model.pth",
)
evaluate(
    "Weizmann",
    ClassifierMOVPFast(size_img=9 * 14 * 14, num_class=5),
    "weizmann_video/test_1000video_final.pt",
    "weizmann_video/result_exp_video.pth",
)
```

Expected output with the matching experimental test tensors and checkpoints:

```text
MNIST: 1942/2000 (97.10%)
Weizmann: 945/1000 (94.50%)
```

## Training and code layout

| Path | Purpose |
| --- | --- |
| [`model/meta_ONN.py`](model/meta_ONN.py) | Optical propagation and feature encoding |
| [`model/digital_classify.py`](model/digital_classify.py) | Image classifier for nine optical feature maps |
| [`model/digital_recon.py`](model/digital_recon.py) | Image reconstruction model implementations |
| [`train_MOVP.py`](train_MOVP.py) | Training and evaluation of the image classifier using `sim_encode` |
| [`weizmann_video/train_video.py`](weizmann_video/train_video.py) | Training and evaluation of the gated temporal classifier using `sim_encode` |
| [`weizmann_video/video_model/digital_classify.py`](weizmann_video/video_model/digital_classify.py) | Gated temporal fusion and video classifiers |

Before running the training scripts, replace their dataset paths and `saving_path` with locations on your machine and create the parent output directory. The image script expects a matching `train_hybrid.pt` and `test_hybrid.pt` pair from `MNIST_data/` or `FashionMNIST_data/`. The video script expects `weizmann_video/train_video_0703_02345.pt` and `weizmann_video/test_video_0703_02345.pt`. It classifies three-frame clips into bend, run, side, walk, and wave. The manuscript describes the subject-independent Weizmann split.

```sh
python train_MOVP.py --num_epochs 50 --learning_rate 0.002
python weizmann_video/train_video.py --num_epochs 50 --learning_rate 0.005
```

Several training tensors are large. The dataset loaders read each split into memory. To reproduce the reported experimental results, use the matching captured feature maps, split, and checkpoints. Repeating the optical measurements and timing and energy benchmarks requires the experimental setup described in the manuscript.

## Manuscript

Danlin Xu, Yuchen Ma, Haoyu Yue, Wenyang Hu, Guangzhou Geng, Baogang Quan, Yunhui Gao, and Liangcai Cao. *A versatile meta-optical vision sensor for efficient perception.*
