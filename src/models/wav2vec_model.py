import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

class EmotionClassifier(nn.Module):
    """
    Wav2Vec2-based model for Emotion Classification.
    """
    def __init__(self, model_name="facebook/wav2vec2-base-960h", num_classes=8, dropout=0.3):
        super().__init__()
        
        # Pretrained backbone
        self.wav2vec = Wav2Vec2Model.from_pretrained(model_name)
        
        # Freeze backbone (Feature extraction mode)
        for param in self.wav2vec.parameters():
            param.requires_grad = False
            
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec(
            input_values,
            attention_mask=attention_mask
        )
        
        # Mean pooling over the sequence length
        hidden_states = outputs.last_hidden_state
        pooled_output = hidden_states.mean(dim=1)
        
        logits = self.classifier(pooled_output)
        return logits
