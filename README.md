# FutureFill: Fast Auto-Regressive Generation for Convolutional Sequence Models

[arXiv Paper](https://arxiv.org/pdf/2410.03766)

This repository implements the **FutureFill** algorithm, an optimized, open-source PyTorch approach to efficient auto-regressive generation in sequence prediction models based on convolutional operators. The repository is a fork of the [Flash STU](https://github.com/windsornguyen/flash-stu) repository and complements their research.

We address the challenge of efficient auto-regressive generation, significantly reducing both the generation time and the cache size required during inference.

## Features

FutureFill reduces generation time from quadratic to quasilinear in the context length and operates exactly without quality-loss approximations. We present our main results in two settings:

1. **Generation from Scratch:** When generating $L$ tokens from scratch, we demonstrate that long convolutional sequence predictors can generate these tokens in total time $O(L \log^2 L)$. This improves upon naive convolution which requires $O(L^2)$ time for generation. We further provide a memory-efficient version wherein the total runtime increases to $O(L^{3/2} \sqrt{\log(L)})$ but the memory requirement is bounded by $O(\sqrt{L \log L})$.

2. **Generation with a Prompt:** When generating $K$ tokens starting from a prompt of length $L$, we show that the total generation time is $O(L \log L + K \log^2 K)$ with a cache size of $O(K)$.

## Installation

**Note: CUDA is required to run code from this repository.**
This repository was tested with:
* Python 3.12.5
* PyTorch 2.4.1
* CUDA 12.4

Install PyTorch with CUDA support:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Install Flash Attention and Flash FFT:
```bash
MAX_JOBS=4 pip install flash-attn --no-build-isolation
pip install git+https://github.com/HazyResearch/flash-fft-conv.git#subdirectory=csrc/flashfftconv
pip install git+https://github.com/HazyResearch/flash-fft-conv.git
```

## Usage

Here is an example of running generation with FutureFill utilizing the `inference_prompt.py` script:

```bash
# Basic generation
python inference_prompt.py

# Using FutureFill
python inference_prompt.py --ff 

# Generating with cache (naive convolution)
python inference_prompt.py --cache
```

## Acknowledgments and Citations

The underlying STU mechanism builds upon the [Spectral State Space Models](https://arxiv.org/abs/2312.06837) paper. Please consider citing the original Flash STU repository representing the architectural baseline.

```bibtex
@article{flashstu,
  title={Flash STU: Fast Spectral Transform Units},
  author={Y. Isabel Liu, Windsor Nguyen, Yagiz Devre, Evan Dogariu, Anirudha Majumdar, Elad Hazan},
  journal={arXiv preprint arXiv:2409.10489},
  year={2024},
  url={https://arxiv.org/abs/2409.10489}
}
```

If you use FutureFill, please cite our paper:
```bibtex
@misc{agarwal2025futurefill,
      title={FutureFill: Fast Generation from Convolutional Sequence Models}, 
      author={Naman Agarwal and Xinyi Chen and Evan Dogariu and Devan Shah and Hubert Strauss and Vlad Feinberg and Daniel Suo and Peter Bartlett and Elad Hazan},
      year={2025},
      eprint={2410.03766},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.03766}, 
}
```
