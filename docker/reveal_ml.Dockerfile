# PyTorch 1.4 + DGL 0.4.3 + gensim 3.8.0, matching the ReVeal and Devign code (2020)
FROM pytorch/pytorch:1.4-cuda10.1-cudnn7-runtime
ENV LD_LIBRARY_PATH=/opt/conda/lib:$LD_LIBRARY_PATH
RUN pip install --no-cache-dir dgl-cu101==0.4.3.post2 gensim==3.8.0 smart_open==1.9.0 tqdm \
    nltk==3.6.7 scikit-learn==0.22.2 imbalanced-learn==0.6.2 networkx==2.4
RUN python -c "import nltk; nltk.download('punkt')"
RUN pip install --no-cache-dir "urllib3==1.25.11" "botocore==1.15.49" "boto3==1.12.49" "s3transfer==0.3.3" && python -c "import urllib3, boto3, gensim; print(\"urllib3\", urllib3.__version__, \"gensim\", gensim.__version__)"
ENV DGLBACKEND=pytorch
WORKDIR /work
