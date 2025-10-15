import cv2
import numpy as np
import torch
    
def preprocess_segmentation(img, target_size=(256, 256)):
    """
    Preprocess image for segmentation task.
    
    """
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Resize and normalize
    img = cv2.resize(img, target_size) / 255.0

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply((img * 255).astype(np.uint8)) / 255.0

    # Replicate the single channel 3 times for the ConvNeXt input
    img = np.repeat(np.expand_dims(img, axis=0), 3, axis=0) # Shape: (3, H, W)
    # Add batch dimension
    img = np.expand_dims(img, axis=0) # Shape: (1, 3, H, W)
    return torch.tensor(img, dtype=torch.float32)
    
def preprocess_classification(img, target_size=(256, 256)):
    """
    Preprocess image for classification task.
    
    """
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Resize and normalize
    img = cv2.resize(img, target_size) / 255.0

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply((img * 255).astype(np.uint8)) / 255.0

    # Replicate the single channel 3 times for the ConvNeXt input
    img = np.repeat(np.expand_dims(img, axis=0), 3, axis=0) # Shape: (3, H, W)
    # Add batch dimension
    img = np.expand_dims(img, axis=0) # Shape: (1, 3, H, W)
    
    return torch.tensor(img, dtype=torch.float32)
