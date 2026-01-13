"""
Temporal Smoothing Module
Provides frame-to-frame smoothing for video detection to reduce flickering
and improve accuracy through temporal averaging.
Based on research showing that temporal smoothing significantly improves
detection stability in real-time applications.
"""

from collections import deque
import numpy as np


class TemporalSmoother:
    """
    Smooths detections across multiple frames using exponential moving average (EMA)
    and temporal voting to reduce flickering and improve accuracy.
    """
    
    def __init__(self, history_size=5, alpha=0.7):
        """
        Initialize temporal smoother.
        
        Args:
            history_size: Number of previous frames to consider (default: 5)
            alpha: EMA smoothing factor (0.0-1.0), higher = more weight to current frame
        """
        self.history_size = history_size
        self.alpha = alpha
        self.detection_history = deque(maxlen=history_size)
        self.score_history = deque(maxlen=history_size)
        
    def smooth_detections(self, current_dets):
        """
        Smooth detections using temporal averaging.
        
        Args:
            current_dets: List of current frame detections
            
        Returns:
            Smoothed detections with improved stability
        """
        if not current_dets:
            self.detection_history.append([])
            self.score_history.append({})
            return current_dets
        
        # Get the best detection from current frame
        best_det = max(current_dets, key=lambda d: d.get("score", 0.0))
        current_class = best_det.get("cls_en", "")
        current_score = best_det.get("score", 0.0)
        
        # Add to history
        self.detection_history.append(current_dets)
        class_scores = {}
        for det in current_dets:
            cls = det.get("cls_en", "")
            score = det.get("score", 0.0)
            if cls not in class_scores:
                class_scores[cls] = []
            class_scores[cls].append(score)
        
        # Average scores per class
        avg_scores = {cls: np.mean(scores) for cls, scores in class_scores.items()}
        self.score_history.append(avg_scores)
        
        # If not enough history, return current detections
        if len(self.detection_history) < 3:
            return current_dets
        
        # Temporal voting: count occurrences of each class in history
        class_counts = {}
        class_avg_scores = {}
        
        for dets, scores in zip(self.detection_history, self.score_history):
            for cls, score in scores.items():
                if cls not in class_counts:
                    class_counts[cls] = 0
                    class_avg_scores[cls] = []
                class_counts[cls] += 1
                class_avg_scores[cls].append(score)
        
        # Calculate final averaged scores
        final_scores = {}
        for cls in class_avg_scores:
            # Weight by frequency and average score
            frequency_weight = class_counts[cls] / len(self.detection_history)
            avg_score = np.mean(class_avg_scores[cls])
            final_scores[cls] = avg_score * (0.5 + 0.5 * frequency_weight)
        
        # Boost confidence for consistently detected objects
        smoothed_dets = []
        for det in current_dets:
            cls = det.get("cls_en", "")
            original_score = det.get("score", 0.0)
            
            # If class appears frequently in history, boost confidence
            if cls in final_scores:
                temporal_score = final_scores[cls]
                # EMA: blend original and temporal scores
                smoothed_score = self.alpha * original_score + (1 - self.alpha) * temporal_score
                
                # Boost if consistently detected
                if class_counts.get(cls, 0) >= 2:
                    smoothed_score = min(1.0, smoothed_score * 1.1)
                
                det_copy = det.copy()
                det_copy["score"] = float(smoothed_score)
                smoothed_dets.append(det_copy)
            else:
                smoothed_dets.append(det)
        
        # Sort by smoothed score
        smoothed_dets.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        
        return smoothed_dets
    
    def reset(self):
        """Reset history (e.g., when switching video sources)."""
        self.detection_history.clear()
        self.score_history.clear()







