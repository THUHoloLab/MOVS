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

### The architecture of the meta-optical vision sensor

![Architecture and working principle of MOVS](./video1.gif)

### Target classification with the meta-optical vision sensor

![Target classification with MOVS](./video2.gif)

### Video-based human action recognition with the meta-optical vision sensor

![Video-based human action recognition with MOVS](./video3.gif)

## Manuscript

Danlin Xu, Yuchen Ma, Haoyu Yue, Wenyang Hu, Guangzhou Geng, Baogang Quan, Yunhui Gao, and Liangcai Cao. *A versatile meta-optical vision sensor for efficient perception.*
