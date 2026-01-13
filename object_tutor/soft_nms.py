"""
Soft-NMS Module
Implements Soft-NMS (Non-Maximum Suppression) for better object detection.
Instead of completely removing overlapping detections, Soft-NMS gradually
decreases their scores, allowing more objects to be detected.
Research shows Soft-NMS improves detection accuracy, especially for
overlapping objects.
"""

import numpy as np


def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) between two boxes."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Calculate intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y2_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # Calculate union
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def soft_nms(boxes, scores, iou_threshold=0.45, sigma=0.5, score_threshold=0.001):
    """
    Soft-NMS: Gradually decrease scores of overlapping boxes instead of removing them.
    
    Args:
        boxes: Array of boxes in (x1, y1, x2, y2) format
        scores: Array of confidence scores
        iou_threshold: IoU threshold for NMS (default: 0.45)
        sigma: Gaussian penalty parameter (default: 0.5)
        score_threshold: Minimum score to keep (default: 0.001)
    
    Returns:
        Indices of boxes to keep after Soft-NMS
    """
    if len(boxes) == 0:
        return np.array([], dtype=int)
    
    # Convert to numpy arrays
    boxes = np.array(boxes)
    scores = np.array(scores)
    
    # Keep track of which boxes to keep
    keep = []
    indices = np.arange(len(boxes))
    
    while len(indices) > 0:
        # Get index of box with highest score
        max_idx = np.argmax(scores[indices])
        max_box_idx = indices[max_idx]
        keep.append(max_box_idx)
        
        # Get the box with highest score
        max_box = boxes[max_box_idx]
        
        # Remove it from consideration
        remaining_indices = np.delete(indices, max_idx)
        
        if len(remaining_indices) == 0:
            break
        
        # Calculate IoU with all remaining boxes
        ious = np.array([
            calculate_iou(max_box, boxes[i]) for i in remaining_indices
        ])
        
        # Apply Soft-NMS: reduce scores based on IoU
        # Higher IoU = greater penalty
        penalties = np.exp(-(ious ** 2) / sigma)
        
        # Update scores of remaining boxes
        scores[remaining_indices] *= penalties
        
        # Keep only boxes above score threshold
        indices = remaining_indices[scores[remaining_indices] >= score_threshold]
    
    return np.array(keep, dtype=int)


def soft_nms_v2(boxes, scores, iou_threshold=0.45, score_threshold=0.25):
    """
    Simplified Soft-NMS version: linear penalty instead of Gaussian.
    Faster and works well in practice.
    
    Args:
        boxes: Array of boxes in (x1, y1, x2, y2) format
        scores: Array of confidence scores
        iou_threshold: IoU threshold for NMS (default: 0.45)
        score_threshold: Minimum score to keep (default: 0.25)
    
    Returns:
        Indices of boxes to keep after Soft-NMS
    """
    if len(boxes) == 0:
        return np.array([], dtype=int)
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    
    keep = []
    indices = np.arange(len(boxes))
    
    while len(indices) > 0:
        max_idx = np.argmax(scores[indices])
        max_box_idx = indices[max_idx]
        
        if scores[max_box_idx] < score_threshold:
            break
            
        keep.append(max_box_idx)
        
        max_box = boxes[max_box_idx]
        remaining_indices = np.delete(indices, max_idx)
        
        if len(remaining_indices) == 0:
            break
        
        # Calculate IoU
        ious = np.array([
            calculate_iou(max_box, boxes[i]) for i in remaining_indices
        ])
        
        # Linear penalty: score *= (1 - iou) if iou > threshold
        # This allows overlapping detections to survive if they're different enough
        penalties = np.where(ious > iou_threshold, 1.0 - ious, 1.0)
        scores[remaining_indices] *= penalties
        
        # Keep boxes above threshold
        indices = remaining_indices[scores[remaining_indices] >= score_threshold]
    
    return np.array(keep, dtype=int)







