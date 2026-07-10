# AI Drug Discovery using Physics-Informed 3D GNNs

This repository contains an advanced spatial molecular property prediction framework integrating 3D Graph Neural Networks (GNNs) with Physics-Informed Neural Networks (PINNs). The architecture explicitly incorporates **Ivan Remizov's differential equation operators (Chernoff approximations)** alongside classical physical chemistry kinetics to model time-evolution chemical systems and cellular diffusion.

## Project Evolution & Core Breakthroughs
The pipeline has been upgraded to operate entirely on continuous **3D spatial quantum-chemical representations**.
* **Stereochemistry & Chirality Processing:** Node features track atomic numbers and spatial chiral tags, enabling the GNN to mathematically distinguish stereoisomers (e.g., alpha vs. beta configurations).
* **3D Distance Geometry Mapping:** Molecular layouts are resolved into 3D conformations using RDKit's ETKDGv3 algorithm. Inter-atomic Euclidean distances (in Angstroms) are embedded directly into edge attributes.
* **NNConv Layer Architecture:** Standard GCN operators are replaced with `NNConv` layers. An internal Multi-Layer Perceptron (MLP) dynamically transforms 3D inter-atomic distances into message-passing weights.
* **Two-Phase Transfer Learning Pattern:** To resolve extreme low-data constraints in kinetic evaluation, the GNN undergoes foundational structural pre-training on a large chemical space (2000+ molecules) before fine-tuning on physical systems.

## Dual-Solver Architecture
The framework coordinates two distinct computational mathematics environments:
1. **Analytical Kinetic Simulator (`mutarotation_solver.py`):** Utilizes classical physical chemistry exponential decay equations to simulate laboratory optical rotation values. This environment serves as an external data generator to build primary ground-truth regression targets.
2. **Operator Physics Engine (`kinetics_solver.py`):** Contains Remezov's operational calculus and Chernoff approximations to solve differential equations step-by-step. This engine is embedded directly into the neural network's loss function during fine-tuning, acting as a soft physical constraint (`physics_penalty`) to guide gradient descent.

## Project Structure
- `src/`: Core Python modules for spatial GNN architectures, dual-solvers, and data structures.
  - `app.py`: Streamlit-powered graphical user interface supporting automated PubChem API name resolution.
  - `evaluate.py`: Evaluation metrics engine computing R², MAE, and RMSE values.
  - `kinetics_solver.py`: Operational core containing the Remezov operator approximation methods for PINN constraints.
  - `mutarotation_solver.py`: Analytical physical chemistry simulator for initial ground-truth dataset synthesis.
  - `models.py`: NNConv-driven graph neural network layer configurations with 3D edge support.
  - `preprocess_tdc_physics.py`: 3D conformation generation and edge distance mapping pipeline.
  - `train_bbbp.py`: Graph classification pipeline evaluating Blood-Brain Barrier Penetration.
  - `train_physics.py`: Multi-phase transfer learning and physical loss optimization routine.
- `results/`: Automatically generated regression alignment profiles and residual error distributions.

## Key Inference Pipelines
1. **Static Property Prediction (`train_bbbp.py`):** Virtual screening for Blood-Brain Barrier Penetration (BBBP) to identify central nervous system active structures using deep graph classification.
2. **Physics-Informed Kinetics (`train_physics.py`):** - **Carbohydrate Mutarotation Kinetics:** Predicting $k_{obs}$ velocity metrics for sugar isomers bound by strict differential equations.
   - **Cell Membrane Permeability (PAMPA):** Simulating active cellular diffusion over time utilizing Fick's laws and Remizov operators.
