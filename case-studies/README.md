# Case Studies: Predictive-Switching Control and Model Predictive Control of Stochastic Gene Regulatory Networks

This directory contains the official MATLAB implementations and initial probability distributions used to reproduce the numerical results of the three case studies presented in the paper:

> **"Predictive-Switching Control of Stochastic Gene Regulatory Networks: A Contractive PIDE Framework"**  
> *Christian Fernández, Manuel Pájaro, Gábor Szederkényi, and Irene Otero-Muras.*

## Abstract

This software provides the numerical implementations of the **Predictive-Switching Control (PSC)** strategy and the adjoint-based **Model Predictive Control (MPC)** benchmark developed for stochastic Gene Regulatory Networks (GRNs). The implementations are based on Partial Integro-Differential Equation (PIDE) models describing the evolution of the probability distributions of the underlying biological systems.

The three case studies illustrate the application of PSC to different stochastic gene regulatory systems and provide a comparison with an adjoint-based MPC implementation using the same case-specific cost functionals. The repository also includes the neural-network-assisted PSC implementation for the three-gene stochastic oscillator.

## Repository Content

### Case Study I – Two-gene system

- `Case_study_1_PSC.m`: MATLAB implementation of the PSC controller.
- `Case_study_1_MPC.m`: MATLAB implementation of the adjoint-based MPC benchmark.
- `PX0_CS1.mat`: Initial probability distribution.

### Case Study II – Stochastic toggle switch

- `Case_study_2_PSC.m`: MATLAB implementation of the PSC controller.
- `Case_study_2_MPC.m`: MATLAB implementation of the adjoint-based MPC benchmark.
- `PX0_CS2.mat`: Initial probability distribution.

### Case Study III – Three-gene stochastic oscillator

- `Case_study_3_PSC.m`: MATLAB implementation of the PSC controller.
- `Case_study_3_MPC.m`: MATLAB implementation of the adjoint-based MPC benchmark.
- `Case_study_3_PSCNN.m`: Neural-network-assisted PSC implementation.
- `PX0_CS3.mat`: Initial probability distribution.
- `NN_PSC.mat`: Trained neural network and input-normalization parameters required by the PSCNN implementation.

## System Requirements

To run the numerical implementations, the following are required:

- **MATLAB R2024a**.
- **Deep Learning Toolbox** for the neural-network-assisted PSC implementation.
- **GPU acceleration:** Optional, where supported by the implementation. CPU execution is also available.

The neural-network training dataset and training script are provided in the `../neural-acceleration/` directory.

## Instructions for Use

1. **Clone the repository:**

   ```bash
   git clone https://github.com/ChristianFdz9/psc-paper-code.git
   cd psc-paper-code/case-studies
   ```

2. **Execute the simulations:** Open MATLAB, set this directory as the current working directory, and run the corresponding function:

   ```matlab
   % Case Study I
   solution = Case_study_1_PSC();
   solution = Case_study_1_MPC();

   % Case Study II
   solution = Case_study_2_PSC();
   solution = Case_study_2_MPC();

   % Case Study III
   solution = Case_study_3_PSC();
   solution = Case_study_3_MPC();
   solution = Case_study_3_PSCNN();
   ```

   The initial probability distributions (`PX0_CS1.mat`, `PX0_CS2.mat`, and `PX0_CS3.mat`) must remain in the same directory as the MATLAB scripts. The neural-network-assisted implementation additionally requires `NN_PSC.mat`.

## Technical Details

The numerical implementations use the PIDE models and discretization settings described in the manuscript. The PSC and MPC controllers are evaluated using the corresponding case-specific cost functionals.

The MPC implementation uses an adjoint-based optimization approach to compute the control inputs over the prediction horizon. The PSC implementation evaluates the admissible control configurations according to the corresponding predictive control strategy.

## Reproduction of Results

The provided scripts reproduce the numerical experiments reported in the manuscript:

- PSC closed-loop control results for the three case studies.
- Adjoint-based MPC benchmark results for the three case studies.
- Neural-network-assisted PSC results for the three-gene stochastic oscillator.
- Control performance and computational-time comparisons between PSC and MPC.

## Technical Environment

All numerical experiments were performed under the following specifications:

- **Processor:** Intel Core i9-14900K CPU (24 cores, 3.2 GHz).
- **Memory:** 128 GB RAM.
- **GPU:** NVIDIA GeForce RTX 4060 (8 GB VRAM).
- **Operating System:** Microsoft Windows 11 (64-bit).
- **Software:** MATLAB R2024a.

## License

See LICENSE file.

## Contact

Christian Fernández — GitHub: ChristianFdz9