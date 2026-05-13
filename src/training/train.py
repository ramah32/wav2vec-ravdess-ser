import os
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
from tqdm import tqdm
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np
import yaml

from src.data.dataset import RAVDESSDataset
from src.models.wav2vec_model import EmotionClassifier
from src.training.utils import set_seed, collate_fn, save_checkpoint
from src.evaluation.metrics import get_classification_report, compute_accuracy
from src.evaluation.confusion_matrix import plot_confusion_matrix

def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip):
    model.train()
    total_loss = 0
    progress_bar = tqdm(loader, desc="Training")
    
    for waveforms, attention_mask, labels in progress_bar:
        waveforms, attention_mask, labels = waveforms.to(device), attention_mask.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(waveforms, attention_mask=attention_mask)
        loss = criterion(outputs, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix(loss=loss.item())
        
    return total_loss / len(loader)

def validate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for waveforms, attention_mask, labels in loader:
            waveforms, attention_mask, labels = waveforms.to(device), attention_mask.to(device), labels.to(device)
            
            outputs = model(waveforms, attention_mask=attention_mask)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return np.array(all_labels), np.array(all_preds)

def main(config_path):
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    set_seed(config['training']['seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data Loading
    full_dataset = RAVDESSDataset(config['data']['raw_dir'], cache=True)
    
    labels = [full_dataset.data_paths[i][1] for i in range(len(full_dataset))]
    train_idx, test_idx = train_test_split(
        np.arange(len(labels)),
        test_size=config['evaluation']['test_size'],
        random_state=config['training']['seed'],
        stratify=labels
    )
    
    train_loader = DataLoader(
        Subset(full_dataset, train_idx), 
        batch_size=config['training']['batch_size'], 
        shuffle=True, 
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        Subset(full_dataset, test_idx), 
        batch_size=config['training']['batch_size'], 
        shuffle=False, 
        collate_fn=collate_fn
    )

    # Model
    model = EmotionClassifier(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        dropout=config['model']['dropout']
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'])
    
    print("\n--- Starting Training ---")
    best_acc = 0.0
    
    for epoch in range(config['training']['epochs']):
        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, config['training']['grad_clip'])
        print(f"Epoch {epoch+1}/{config['training']['epochs']} - Loss: {avg_loss:.4f}")
        
        y_true, y_pred = validate(model, test_loader, device)
        acc = compute_accuracy(y_true, y_pred)
        print(f"Validation Accuracy: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            checkpoint_path = os.path.join(config['data']['output_dir'], "models", "best_model.pt")
            save_checkpoint(model, optimizer, epoch, acc, checkpoint_path)
            print("New best model saved!")

    # Final Evaluation
    print("\n--- Final Evaluation ---")
    best_checkpoint = torch.load(os.path.join(config['data']['output_dir'], "models", "best_model.pt"))
    model.load_state_dict(best_checkpoint['model_state_dict'])
    
    y_true, y_pred = validate(model, test_loader, device)
    
    report = get_classification_report(y_true, y_pred, list(RAVDESSDataset.EMOTION_NAMES.values()))
    print(report)
    
    plot_confusion_matrix(
        y_true, y_pred, 
        list(RAVDESSDataset.EMOTION_NAMES.values()),
        save_path=os.path.join(config['data']['output_dir'], "plots", "confusion_matrix.png")
    )

if __name__ == "__main__":
    main("configs/config.yaml")
