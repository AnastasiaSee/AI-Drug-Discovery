# AI Drug Discovery using Physics-Informed GNNs

This repository contains an advanced molecular property prediction pipeline integrating Graph Neural Networks (GNNs) with Physics-Informed Neural Networks (PINNs). The core architecture incorporates **Ivan Remizov's second-order differential equation solvers (Chernoff approximations)** to model chemical and diffusion kinetics.

## Project Structure
- `src/`: Core Python modules for GNN architectures, physics solvers, and data routines.
- `data/`: Directory for molecular graphs and datasets (stored locally).
- `models/`: Storage for checkpointed PyTorch model weights.

## Key Pipelines
1. **Static Property Prediction:** Virtual screening for Blood-Brain Barrier Penetration (BBBP).
2. **Physics-Informed Kinetics:** - Carbohydrate Mutarotation Kinetics (Kinetics & Diffusion).
   - Cell Membrane Permeability (PAMPA) using Fick's laws and Remizov solvers.

## Installation & Usage

Clone the repository and install dependencies:
```bash
git clone [https://github.com/YOUR_USERNAME/AI-Drug-Discovery.git](https://github.com/YOUR_USERNAME/AI-Drug-Discovery.git)
cd AI-Drug-Discovery
pip install -r requirements.txt
