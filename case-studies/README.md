

\# Case Studies: PSC and MPC Implementations



This directory contains the MATLAB implementations and initial probability distributions used to reproduce the numerical results of the three case studies presented in the paper. It includes the Predictive Switching Control (PSC) algorithms, the adjoint-based Model Predictive Control (MPC) benchmark, and the neural-network-assisted PSC implementation.



\## Contents



\### Case Study I – Two-gene system



\- `Case\_study\_1\_PSC.m`: Predictive Switching Control implementation.

\- `Case\_study\_1\_MPC.m`: Adjoint-based MPC implementation.

\- `PX0\_CS1.mat`: Initial probability distribution.



\### Case Study II – Stochastic toggle switch



\- `Case\_study\_2\_PSC.m`: Predictive Switching Control implementation.

\- `Case\_study\_2\_MPC.m`: Adjoint-based MPC implementation.

\- `PX0\_CS2.mat`: Initial probability distribution.



\### Case Study III – Three-gene stochastic oscillator



\- `Case\_study\_3\_PSC.m`: Exhaustive Predictive Switching Control implementation.

\- `Case\_study\_3\_MPC.m`: Adjoint-based MPC implementation.

\- `Case\_study\_3\_PSCNN.m`: Neural-network-assisted PSC implementation.

\- `PX0\_CS3.mat`: Initial probability distribution.

\- `NN\_PSC.mat`: Trained neural network and input-normalization parameters required by the PSCNN implementation.



The dataset and training scripts used to generate the neural-network model are available in the `../neural-acceleration/` directory.



\## Requirements



\- MATLAB R2024a (version used for the reported simulations).

\- Deep Learning Toolbox is required to run `Case\_study\_3\_PSCNN.m`.

\- GPU acceleration is optional. The implementations use a compatible GPU when available; otherwise, they can run on the CPU. GPU execution requires Parallel Computing Toolbox.



\## Running the simulations



Place all files in this directory and set it as the current MATLAB working directory.



Each simulation can be executed by calling its corresponding function:



```matlab

% Case Study I

solution = Case\_study\_1\_PSC();

solution = Case\_study\_1\_MPC();



% Case Study II

solution = Case\_study\_2\_PSC();

solution = Case\_study\_2\_MPC();



% Case Study III

solution = Case\_study\_3\_PSC();

solution = Case\_study\_3\_MPC();

solution = Case\_study\_3\_PSCNN();

```



The initial distribution files (`PX0\_CS1.mat`, `PX0\_CS2.mat`, and `PX0\_CS3.mat`) must remain in the same directory as the corresponding MATLAB scripts. The neural-network-assisted implementation additionally requires `NN\_PSC.mat`.



Each function returns a `solution` structure and generates the corresponding numerical plots and performance information.



