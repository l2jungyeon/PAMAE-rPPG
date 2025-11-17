conda remove --name rppg-toolbox --all -y
conda create -n rppg-toolbox python=3.10.14 pytorch=2.5.1 torchvision=0.20.1 torchaudio=2.5.1 pytorch-cuda=11.8 -c pytorch -q -y 