### jax-forge 

jax-forge utilizes the jax-fem solver to simulate forging operations. We make use of the original jax-fem
solver and plasticity problem definition to model various deformation boundary conditions. 

## Original jax-fem library
https://github.com/deepmodeling/jax-fem

## jax-fem paper reference
https://arxiv.org/abs/2212.00964




### Installation Instructions for WSL2 Ubuntu
```bash
conda env create -n ENVNAME -f environment.yml
conda activate ENVNAME
cd ..
pip install -e .
pip install -U "jax[cuda12]" # or just "jax" for cpu
```
## FOR GPU
You also need to install CUDA for WSL2
(see https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

I then also needed to run
```bash
sudo apt-get install libxcursor1
```


