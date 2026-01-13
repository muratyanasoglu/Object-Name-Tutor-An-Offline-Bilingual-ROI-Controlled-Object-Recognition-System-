"""
Video Processing Module
Handles video file processing, frame extraction, and annotated video export.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Callable
import time


class VideoProcessor:
    """Process video files frame by frame with detection."""
    
    def __init__(self, detector, classifier=None, accuracy_enhancer=None, temporal_smoother=None):
        self.detector = detector
        self.classifier = classifier
        self.accuracy_enhancer = accuracy_enhancer
        self.temporal_smoother = temporal_smoother
        self.current_video = None
        self.current_frame_idx = 0
        self.total_frames = 0
        self.fps = 30.0
        self.video_writer = None
        
    def open_video(self, video_path: str) -> bool:
        """Open a video file for processing."""
        try:
            self.current_video = cv2.VideoCapture(video_path)
            if not self.current_video.isOpened():
                return False
            
            self.total_frames = int(self.current_video.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = self.current_video.get(cv2.CAP_PROP_FPS) or 30.0
            self.current_frame_idx = 0
            return True
        except Exception:
            return False
    
    def close_video(self):
        """Close the current video file."""
        if self.current_video:
            self.current_video.release()
            self.current_video = None
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
    
    def read_next_frame(self) -> Optional[np.ndarray]:
        """Read the next frame from video."""
        if not self.current_video or not self.current_video.isOpened():
            return None
        
        ret, frame = self.current_video.read()
        if ret:
            self.current_frame_idx += 1
            return frame
        return None
    
    def seek_frame(self, frame_number: int) -> bool:
        """Seek to a specific frame number."""
        if not self.current_video:
            return False
        self.current_video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        self.current_frame_idx = frame_number
        return True
    
    def process_frame(self, frame: np.ndarray, draw_function: Optional[Callable] = None, 
                     preprocess: bool = True, primary: str = "en") -> Dict:
        """Process a single frame with detection."""
        from .image_enhancer import preprocess_for_detection
        
        try:
            # Preprocess frame
            if preprocess:
                frame_enhanced = preprocess_for_detection(frame, enable_enhancement=True)
            else:
                frame_enhanced = frame
            
            # Detect objects
            dets = self.detector.detect(frame_enhanced)
            
            # Refine with classifier if available
            if self.classifier:
                dets = self._refine_with_classifier(frame, dets)
            
            # Enhance accuracy
            if self.accuracy_enhancer:
                dets = self.accuracy_enhancer(dets, frame.shape, img_bgr=frame)
            
            # Apply temporal smoothing if available
            if self.temporal_smoother:
                dets = self.temporal_smoother.smooth_detections(dets)
            
            # Draw detections if function provided
            if draw_function:
                annotated_frame = draw_function(frame.copy(), dets, primary=primary)
            else:
                annotated_frame = frame
            
            return {
                "frame": annotated_frame,
                "detections": dets,
                "frame_number": self.current_frame_idx,
                "timestamp": self.current_frame_idx / self.fps if self.fps > 0 else 0
            }
        except Exception as e:
            return {
                "frame": frame,
                "detections": [],
                "frame_number": self.current_frame_idx,
                "timestamp": self.current_frame_idx / self.fps if self.fps > 0 else 0,
                "error": str(e)
            }
    
    def _refine_with_classifier(self, frame, dets):
        """Refine detections with classifier (if available)."""
        if not self.classifier:
            return dets
        
        h, w = frame.shape[:2]
        refined = []
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(w-1, x2); y2 = min(h-1, y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size <= 0:
                refined.append(d)
                continue
            try:
                top = self.classifier.classify(crop, topk=3)
                if top and top[0].get("score", 0) > d.get("score", 0) + 0.15:
                    d["score"] = max(d.get("score", 0), top[0].get("score", 0) * 0.7)
            except Exception:
                pass
            refined.append(d)
        return refined
    
    def process_video(self, progress_callback: Optional[Callable] = None, 
                     frame_skip: int = 1, draw_function: Optional[Callable] = None,
                     primary: str = "en") -> List[Dict]:
        """Process entire video and return results."""
        results = []
        if not self.current_video:
            return results
        
        self.seek_frame(0)
        
        while True:
            frame = self.read_next_frame()
            if frame is None:
                break
            
            # Skip frames if needed (for faster processing)
            if (self.current_frame_idx - 1) % frame_skip != 0:
                continue
            
            result = self.process_frame(frame, draw_function, primary=primary)
            results.append(result)
            
            # Progress callback
            if progress_callback:
                progress = (self.current_frame_idx / self.total_frames) * 100 if self.total_frames > 0 else 0
                progress_callback(progress, self.current_frame_idx, self.total_frames)
        
        return results
    
    def export_annotated_video(self, output_path: str, codec: str = "mp4v", 
                              draw_function: Optional[Callable] = None,
                              primary: str = "en", frame_skip: int = 1) -> bool:
        """Export processed video with annotations."""
        if not self.current_video:
            return False
        
        # Get video properties
        width = int(self.current_video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.current_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.fps
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not self.video_writer.isOpened():
            return False
        
        # Process and write frames
        self.seek_frame(0)
        frame_count = 0
        
        while True:
            frame = self.read_next_frame()
            if frame is None:
                break
            
            # Skip frames if needed
            if (self.current_frame_idx - 1) % frame_skip != 0:
                continue
            
            result = self.process_frame(frame, draw_function, primary=primary)
            annotated_frame = result["frame"]
            
            # Resize if needed (shouldn't be, but safety check)
            if annotated_frame.shape[:2] != (height, width):
                annotated_frame = cv2.resize(annotated_frame, (width, height))
            
            self.video_writer.write(annotated_frame)
            frame_count += 1
        
        self.video_writer.release()
        self.video_writer = None
        return True
    
    def get_key_frames(self, num_key_frames: int = 10) -> List[int]:
        """Extract key frame indices (evenly spaced)."""
        if not self.total_frames or num_key_frames <= 0:
            return []
        
        step = max(1, self.total_frames // num_key_frames)
        key_frames = [i * step for i in range(num_key_frames)]
        return key_frames[:self.total_frames]






