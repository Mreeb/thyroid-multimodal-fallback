import os
import sys
import torch
import torch.nn as nn
import yaml


from src.data.dataset import build_dataloaders
from src.models.model import build_model_from_config
from src.train import run_training_experiment, seed_everything


def run_smoke_test(config_path: str = "configs/resnet50.yaml") -> bool:
    print("=" * 70)
    print("PHASE 4: SMOKE TEST SUITE EXECUTION")
    print("=" * 70)
    
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    seed = cfg.get("seed", 42)
    seed_everything(seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Smoke Tests on device: {device}")
    
    # -------------------------------------------------------------------------
    # STAGE 1: 1-BATCH OVERFIT TEST (32 SAMPLES)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("STAGE 1: 1-BATCH OVERFIT TEST (32 samples)")
    print("-" * 70)
    
    train_loader, _, _ = build_dataloaders(
        manifest_path=cfg["data"]["manifest_path"],
        patients_path=cfg["data"]["patients_path"],
        image_size=cfg["data"]["image_size"],
        batch_size=32,
        num_workers=0,
        pin_memory=False,
        sample_patients=60,
        seed=seed
    )
    
    batch = next(iter(train_loader))
    images, tabular, labels, _ = batch
    images = images.to(device)
    tabular = tabular.to(device)
    labels = labels.to(device).unsqueeze(-1)
    
    test_cfg = yaml.safe_load(yaml.dump(cfg))
    test_cfg["model"]["modality_dropout_p"] = 0.0 # disable dropout during overfit
    test_cfg["model"]["dropout"] = 0.0
    
    model = build_model_from_config(test_cfg).to(device)
    model.train()
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    
    final_loss = 1.0
    target_loss = 0.05
    max_steps = 75
    
    print(f"Training on 1 batch for up to {max_steps} iterations...")
    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images, tabular=tabular)
            loss = criterion(logits, labels)
            
        loss.backward()
        optimizer.step()
        
        final_loss = loss.item()
        if step % 15 == 0 or final_loss < target_loss:
            print(f"  Step {step:02d}/{max_steps:02d} | Loss: {final_loss:.6f}")
        if final_loss < target_loss:
            break
            
    if final_loss < target_loss:
        print(f"\n>> [PASS] Stage 1: 1-Batch Overfit (Loss converged to {final_loss:.4f} < {target_loss})")
        stage1_pass = True
    else:
        print(f"\n>> [FAIL] Stage 1: 1-Batch Overfit (Loss remained at {final_loss:.4f})")
        stage1_pass = False
        
    # -------------------------------------------------------------------------
    # STAGE 2: 200-PATIENT 2-EPOCH END-TO-END PIPELINE TEST
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("STAGE 2: 200-PATIENT 2-EPOCH END-TO-END PIPELINE TEST")
    print("-" * 70)
    
    # Use 2 workers on Windows for safety and speed
    smoke_cfg = yaml.safe_load(yaml.dump(cfg))
    smoke_cfg["data"]["num_workers"] = 2
    
    try:
        summary = run_training_experiment(
            cfg=smoke_cfg,
            run_name="smoke_test_200p_2ep",
            image_only_override=False,
            sample_patients=200,
            max_epochs_override=2
        )
        val_auc = summary.get("best_val_pat_auc", 0.0)
        print(f"\n>> [PASS] Stage 2: 200-Patient 2-Epoch Pipeline (Run succeeded, Val Patient AUC: {val_auc:.4f})")
        stage2_pass = True
    except Exception as e:
        print(f"\n>> [FAIL] Stage 2: 200-Patient 2-Epoch Pipeline encountered error: {e}")
        import traceback
        traceback.print_exc()
        stage2_pass = False
        
    print("\n" + "=" * 70)
    if stage1_pass and stage2_pass:
        print("ALL SMOKE TESTS [PASSED]! The training pipeline is fully verified and ready.")
        print("=" * 70)
        return True
    else:
        print("SMOKE TESTS [FAILED]! Review errors above before proceeding to full bake-off.")
        print("=" * 70)
        return False


if __name__ == "__main__":
    success = run_smoke_test()
    sys.exit(0 if success else 1)
