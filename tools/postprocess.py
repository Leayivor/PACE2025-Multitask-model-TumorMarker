import cv2
import numpy as np
import torch


def postprocess_segmentation(seg_output, original_size):
    """
    Postprocess segmentation output to create clean binary masks.
    
    """
    seg_output = seg_output[0]
    seg_probs = torch.sigmoid(seg_output)
    binary_mask = (seg_probs > 0.5).cpu().numpy().astype(np.uint8).squeeze()
    original_h, original_w = map(int, original_size)
    mask_resized = cv2.resize(binary_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

    return mask_resized


def postprocess_classification(cls_output):
    """
    Postprocess classification output to get predicted class.
    
    """
    cls_probs = torch.softmax(cls_output, dim=1)
    cls_label = torch.argmax(cls_probs, dim=1)

    class_map = {0: "Benign", 1: "Malignant", 2: "Normal"}
    predicted_class = class_map[cls_label.item()]
    
    return predicted_class