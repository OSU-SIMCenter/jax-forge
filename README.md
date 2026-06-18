# jax-forge
An incremental forge process model built on JAX-FEM. Built for the purposes of modeling forging operations and creating synthetic datasets

To run heuristic cogging sequences see cogging/heuristic_cogging.py. Resulting data is stored in SQLite database in data folder.


## Original jax-fem library
https://github.com/deepmodeling/jax-fem
[tutorial](https://github.com/tianjuxue/jax-fem/tree/main/demos)

## jax-fem paper reference
https://arxiv.org/abs/2212.00964


## Installation Instructions (MacOS and Linux)
 - Currently JAX-FEM does not run well on Windows due to limitations of the Petsc

```
conda env create -n ENVNAME -f environment.yml
conda activate ENVNAME

pip install -e . #Installs jax-fem as jax_fem from pyproject.toml

#If using GPU
pip install -U "jax[cuda12]"

#If no GPU
pip install jax

```



To generate a dataset
