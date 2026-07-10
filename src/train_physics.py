import logging
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from evaluate import evaluate_model

from models import get_model
from graph import load_graph_dataset
from kinetics_solver import RemezovPhysicsSolver

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def adjust_model_output_layer(model, out_features: int):
    """
    Safely accesses and overwrites the final classification or projection layer
    of the model, checking for nested sequential containers.
    """
    if hasattr(model, 'lin'):
        if isinstance(model.lin, torch.nn.Linear):
            in_features = model.lin.in_features
            model.lin = torch.nn.Linear(in_features, out_features)
        elif isinstance(model.lin, torch.nn.Sequential):
            in_features = model.lin[0].in_features
            model.lin = torch.nn.Linear(in_features, out_features)
            
    elif hasattr(model, 'classifier'):
        if isinstance(model.classifier, torch.nn.Linear):
            in_features = model.classifier.in_features
            model.classifier = torch.nn.Linear(in_features, out_features)
        elif isinstance(model.classifier, torch.nn.Sequential):
            # Locate the input dimensionality of the very first inner linear layer
            in_features = model.classifier[0].in_features
            model.classifier = torch.nn.Linear(in_features, out_features)
            
    return model

def train_physics_pipeline(epochs_pretrain: int = 200, epochs_fine_tune: int = 600):
    """
    Executes a multi-phase transfer learning routine for Physics-Informed GNNs.
    Phase 1: Pre-trains topological graph layers on large structural datasets.
    Phase 2: Fine-tunes embeddings bound by Remezov-Chernoff evolution operators.
    """
    logger.info("PHASE 1: Initializing GNN structural pre-training on large chemical spaces.")
    solver = RemezovPhysicsSolver(n_steps=20)
    
    # Load foundational high-volume molecular graphs for structural initialization
    base_graphs = load_graph_dataset("data/processed/permeability_graphs.pt")
    train_base, _ = train_test_split(base_graphs, test_size=0.2, random_state=42)
    base_loader = DataLoader(train_base, batch_size=16, shuffle=True)
    
    # Initialize structural deep graph convolution network
    model = get_model("gcn", input_dim=2, hidden_dim=64)
    
    # Securely adjust final projection to out_features=1 for single-logit pre-training
    model = adjust_model_output_layer(model, out_features=1)
        
    base_optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    pretrain_criterion = torch.nn.BCEWithLogitsLoss()
    
    # Optimize topological parameters over high-volume chemical configurations
    for epoch in range(epochs_pretrain):
        model.train()
        total_pretrain_loss = 0
        for batch in base_loader:
            base_optimizer.zero_grad()
            predictions = model(batch).view(-1)
            loss = pretrain_criterion(predictions, batch.y.float())
            loss.backward()
            base_optimizer.step()
            total_pretrain_loss += loss.item()
            
        if (epoch + 1) % 50 == 0:
            avg_loss = total_pretrain_loss / len(base_loader)
            logger.info(f"[Pre-train] Epoch {epoch+1:03d}/{epochs_pretrain} | Structural Base Loss: {avg_loss:.4f}")
            
    logger.info("PHASE 1 Complete: Structural chemical abstractions successfully encoded.")

    # =====================================================================
    # PHASE 2: PHYSICALLY CONSTRAINED FINE-TUNING VIA REMEZOV MECHANICS
    # =====================================================================
    logger.info("PHASE 2: Transitioning pre-trained weights to mentor carbohydrate kinetics profile.")
    
    # Readjust final output layer to safely receive continuous physical constants
    model = adjust_model_output_layer(model, out_features=1)
        
    # Load mentor's experimental carbohydrate kinetic dataset
    kinetic_graphs = load_graph_dataset("data/processed/carbohydrates_graphs.pt")
    kinetic_loader = DataLoader(kinetic_graphs, batch_size=2, shuffle=True)
    
    # Employ a conservative learning rate to preserve pre-trained graph weights
    fine_tune_optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    regression_criterion = torch.nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(fine_tune_optimizer, mode='min', patience=40, factor=0.5)
    
    for epoch in range(epochs_fine_tune):
        model.train()
        total_fine_tune_loss = 0
        for batch in kinetic_loader:
            fine_tune_optimizer.zero_grad()
            network_output = model(batch).view(-1)
            
            k_obs_predicted = network_output * 0.01
            concentration_initial = torch.ones_like(k_obs_predicted)
            
            concentration_calculated = solver.solve_mutarotation(concentration_initial, k_obs_predicted, dt=0.1)
            
            scaled_pred = k_obs_predicted * 100.0
            scaled_true = batch.y.float() * 100.0
            
            data_loss = regression_criterion(scaled_pred, scaled_true)
            physics_penalty = regression_criterion(concentration_calculated, torch.full_like(concentration_calculated, 0.77))
            
            composite_loss = data_loss + 0.01 * physics_penalty
            composite_loss.backward()
            fine_tune_optimizer.step()
            total_fine_tune_loss += composite_loss.item()
            
        avg_fine_tune_loss = total_fine_tune_loss / len(kinetic_loader)
        # REMOVED: scheduler.step() is deleted here to keep LR constant and let weights move
        
        if (epoch + 1) % 50 == 0:
            current_lr = fine_tune_optimizer.param_groups[0]['lr']
            logger.info(f"[Fine-Tune] Epoch {epoch+1:03d}/{epochs_fine_tune} | Physical Loss: {avg_fine_tune_loss:.5f} | LR: {current_lr:.6f}")

    # =====================================================================
    # PHASE 3: EVALUATION PROFILE & MODEL VALIDATION
    # =====================================================================
    logger.info("PHASE 3: Initiating evaluation run across complete carbohydrate spectrum.")
    model.eval()
    ground_truth_constants, predicted_constants = [], []
    
    validation_loader = DataLoader(kinetic_graphs, batch_size=1)
    with torch.no_grad():
        for batch in validation_loader:
            output = model(batch).view(-1)
            bounded_output = output * 0.01
            predicted_constants.extend(bounded_output.cpu().numpy())
            ground_truth_constants.extend(batch.y.cpu().numpy())

    # Execute universal regression metrics engine
    evaluate_model(
        y_true=ground_truth_constants,
        y_pred=predicted_constants,
        model_name="mutarotation_gnn_physics",
        task_type="regression"
    )
    logger.info("Pipeline tracking validation metrics generated successfully.")

if __name__ == "__main__":
    train_physics_pipeline(epochs_pretrain=200, epochs_fine_tune=600)