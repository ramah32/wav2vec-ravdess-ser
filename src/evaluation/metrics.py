import numpy as np
from sklearn.metrics import classification_report, accuracy_score

def get_classification_report(y_true, y_pred, target_names):
    """Generate detailed classification report."""
    return classification_report(y_true, y_pred, target_names=target_names)

def compute_accuracy(y_true, y_pred):
    """Compute overall accuracy."""
    return accuracy_score(y_true, y_pred)
