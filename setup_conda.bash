#!/usr/bin/env bash
# Copyright (c) 2025 PettingLLMs Contributors
# SPDX-License-Identifier: MIT
#
# PettingLLMs Conda Environment Setup Script
#
# This script automates the setup of a Conda environment and installs
# all required dependencies for the PettingLLMs project, including PyTorch and
# flash-attention with proper build isolation handling.
#
# Usage:
#   bash setup_conda.bash [--name ENV_NAME]
#
# Requirements:
#   - Conda (Anaconda or Miniconda)
#   - Git (for submodule management)
#   - CUDA 12.8+ (for GPU support)
#   - At least 10GB free disk space

set -euo pipefail

# Color codes for output
readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly NC='\033[0m' # No Color

# Configuration
readonly PYTHON_VERSION="3.12"
readonly CONDA_ENV_NAME="pettingllms"
readonly PYTORCH_VERSION="2.7.1"
readonly TORCHVISION_VERSION="0.22.1"
readonly TORCHAUDIO_VERSION="2.7.1"
readonly FLASH_ATTN_VERSION="2.8.3"
readonly CUDA_VERSION="cu128"
readonly REQUIREMENTS_FILE="requirements_venv.txt"

# Utility functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $*"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $*"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $*"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $*" >&2
}

print_header() {
    echo ""
    echo "========================================"
    echo "$*"
    echo "========================================"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."

    # Check if conda is available
    if ! command -v conda &> /dev/null; then
        log_error "conda is not installed or not in PATH"
        log_info "Please install Miniconda or Anaconda: https://docs.conda.io/en/latest/miniconda.html"
        exit 1
    fi

    # Check if git is available
    if ! command -v git &> /dev/null; then
        log_error "Git is not installed or not in PATH"
        log_info "Please install Git: sudo apt install git"
        exit 1
    fi

    log_info "Found conda: $(conda --version)"

    # Check if requirements file exists
    if [[ ! -f "${REQUIREMENTS_FILE}" ]]; then
        log_error "Requirements file not found: ${REQUIREMENTS_FILE}"
        exit 1
    fi

    log_success "Prerequisites check passed"
}

# Create conda environment
setup_conda_env() {
    print_header "Step 1/6: Setting up Conda environment"

    # Remove existing environment if it exists
    if conda env list | grep -qE "^${CONDA_ENV_NAME}\s"; then
        log_warning "Conda environment '${CONDA_ENV_NAME}' already exists, removing it..."
        conda env remove -n "${CONDA_ENV_NAME}" -y
    fi

    log_info "Creating conda environment: ${CONDA_ENV_NAME} (Python ${PYTHON_VERSION})"
    conda create -n "${CONDA_ENV_NAME}" python="${PYTHON_VERSION}" -y

    log_success "Conda environment '${CONDA_ENV_NAME}' created"
}

# Initialize and update git submodules and install verl
init_submodules() {
    print_header "Step 2/6: Initializing git submodules and installing verl"

    log_info "Initializing and updating git submodules..."
    git submodule update --init --recursive
    log_success "Git submodules updated successfully"

    log_info "Installing verl in editable mode..."
    cd verl
    conda run --no-capture-output -n "${CONDA_ENV_NAME}" pip install -e .
    cd ..
    log_success "Successfully installed verl"
}

# Upgrade pip tools
upgrade_pip() {
    print_header "Step 3/6: Upgrading pip tools"

    log_info "Upgrading pip, setuptools, and wheel..."
    conda run --no-capture-output -n "${CONDA_ENV_NAME}" python -m pip install --upgrade pip setuptools wheel --quiet
    log_success "pip tools upgraded"
}

# Install PyTorch
install_pytorch() {
    print_header "Step 4/6: Installing PyTorch"

    log_info "Installing PyTorch ${PYTORCH_VERSION} with CUDA ${CUDA_VERSION}"
    conda run --no-capture-output -n "${CONDA_ENV_NAME}" pip install \
        "torch==${PYTORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}"
    log_success "PyTorch installation completed"
}

# Install flash-attn
install_flash_attn() {
    print_header "Step 5/6: Installing flash-attn"

    log_info "Installing flash-attn ${FLASH_ATTN_VERSION}"
    conda run --no-capture-output -n "${CONDA_ENV_NAME}" pip install ninja --quiet || true
    conda run --no-capture-output -n "${CONDA_ENV_NAME}" pip install "flash-attn==${FLASH_ATTN_VERSION}" --no-build-isolation
    log_success "flash-attn installation completed"
}

# Install remaining requirements
install_requirements() {
    print_header "Step 6/6: Installing project dependencies"

    log_info "Installing dependencies from ${REQUIREMENTS_FILE}"
    conda run --no-capture-output -n "${CONDA_ENV_NAME}" pip install -r "${REQUIREMENTS_FILE}"
    log_success "All dependencies installed successfully"
}

# Print completion message
print_completion() {
    print_header "Installation Complete"

    echo ""
    log_success "Conda environment setup completed successfully!"
    echo ""
    echo "To activate the conda environment, run:"
    echo "  conda activate ${CONDA_ENV_NAME}"
    echo ""
    echo "To verify the installation, run:"
    echo "  python -c 'import torch; print(torch.__version__)'"
    echo ""
}

# Error handler
error_handler() {
    local exit_code=$?
    log_error "Setup failed with exit code ${exit_code}"
    echo ""
    echo "Common fixes:"
    echo "  conda install git"
    echo "  git submodule update --init --recursive"
    echo ""
    exit "${exit_code}"
}

# Main function
main() {
    trap error_handler ERR

    print_header "PettingLLMs Conda Environment Setup"
    check_prerequisites
    # setup_conda_env
    # init_submodules
    # upgrade_pip
    # install_pytorch
    # install_flash_attn
    install_requirements
    conda run --no-capture-output -n "${CONDA_ENV_NAME}" pip install -e .
    print_completion
}

# Run main function
main "$@"
