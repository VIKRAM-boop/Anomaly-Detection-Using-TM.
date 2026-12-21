#!/bin/bash
# Runs on the GCP VM (Ubuntu 22.04): Python 3.12 via miniforge, pinned packages.
set -e
sudo apt-get update -qq && sudo apt-get install -y -qq build-essential pv > /dev/null
[ -d $HOME/mf ] || { curl -sL https://github.com/conda-forge/miniforge/releases/download/24.3.0-0/Miniforge3-24.3.0-0-Linux-x86_64.sh -o mf.sh && bash mf.sh -b -p $HOME/mf; }
$HOME/mf/bin/mamba install -y -q python=3.12.4 > /dev/null
$HOME/mf/bin/python -m pip install -q numpy==1.26.4 pandas==2.2.2 pyarrow==14.0.2 scipy==1.13.1 scikit-learn==1.4.2 \
  imbalanced-learn==0.12.3 tmu==0.7.1 xgboost==3.4.1 lightgbm==4.7.0 numba==0.59.1 matplotlib==3.8.4
sudo mkdir -p /opt/anaconda3/bin && sudo ln -sf $HOME/mf/bin/python /opt/anaconda3/bin/python3
/opt/anaconda3/bin/python3 -c "import tmu, numpy, sklearn, xgboost; print('env ok', tmu.__version__ if hasattr(tmu,'__version__') else '', numpy.__version__)"
nproc; free -g | head -2
