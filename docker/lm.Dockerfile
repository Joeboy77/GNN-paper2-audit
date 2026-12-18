# Code language model baseline (UniXcoder) on GTX 1660 Ti: PyTorch 2.1 + CUDA 11.8
FROM pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime
RUN pip install --no-cache-dir transformers==4.36.2 scikit-learn==1.3.2 numpy==1.26.4
ENV HF_HOME=/work/data/hf
WORKDIR /work
