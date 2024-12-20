# Use Python 3.9 as the base image
FROM python:3.9-slim AS builder

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    gfortran \
    libopenblas-dev \
    liblapack-dev \
    wget \
    libopenmpi-dev \
    openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

# Install pip and wheel
RUN pip install --no-cache-dir --upgrade pip wheel

# Install mpi4py (dependency for petsc4py)
RUN pip install --no-cache-dir mpi4py

# Install petsc and petsc4py
RUN pip install --no-cache-dir petsc petsc4py

# Start a new stage
FROM python:3.9-slim

# Install runtime MPI libraries and build tools
RUN apt-get update && apt-get install -y \
    libglu1-mesa \
    libgl1-mesa-glx \
    libxcursor1 \
    libxinerama1 \
    libxrandr2 \
    libxi6 \
    libxft2 \
    build-essential \
    libopenmpi-dev \
    openmpi-bin \
    liblapack-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder stage
COPY --from=builder /usr/local /usr/local

# Set up a working directory
WORKDIR /app

RUN pip install -U jax

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

COPY jax_fem ./fem
RUN pip install -e ./fem

COPY simulation_libatry ./src



# The command to run when the container starts
CMD ["python", "./src/app.py"]