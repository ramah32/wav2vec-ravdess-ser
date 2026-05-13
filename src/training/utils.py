import torch
import random
import numpy as np
from torch.nn.utils.rnn import pad_sequence

def set_seed(seed=42):
    """Ensure reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def collate_fn(batch):
    """Custom collate function for variable length audio sequences."""
    waveforms = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    
    # Pad sequences to the same length in this batch
    waveforms = pad_sequence(waveforms, batch_first=True, padding_value=0.0)
    
    # Create attention mask (1 for real data, 0 for padding)
    attention_mask = (waveforms != 0.0).long()
    
    return waveforms, attention_mask, labels

def save_checkpoint(model, optimizer, epoch, accuracy, path):
    """Save model checkpoint."""
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy,
    }
    torch.save(state, path)
