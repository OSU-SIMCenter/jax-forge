# jax-forge
An incremental forge process model built on JAX-FEM. Built for the purposes of modeling forging operations with differentiability.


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
pip install "jax[cuda12]==0.5.3"

#If no GPU
pip install "jax==0.5.3"

```

## Docker

### Building the image

To build the cpu image:

```{console}
docker build -t jaxfem-cpu .
```

To run:

```{console}
docker run --rm -p 5000:5000 jaxfem-cpu
```

### Running the image

To run the image:

```{console}
docker run --rm -p 5000:5000 jaxfem-cpu
```

> If running mac, you may need to use a different port number.
