"""
Image Enhancement Module
Improves detection accuracy by preprocessing images before detection.
Based on best practices from research and similar projects.
"""

import cv2
import numpy as np

def enhance_image(img_bgr):
    """
    Enhance image for better object detection.
    Applies multiple enhancement techniques:
    - Histogram equalization for better contrast
    - Sharpening for clearer edges
    - Noise reduction for cleaner images
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    
    # Convert to LAB color space for better enhancement
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Better than regular histogram equalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    
    # Merge channels back
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    # Light denoising (preserve edges)
    enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 3, 3, 7, 21)
    
    return enhanced

def adaptive_brightness(img_bgr):
    """
    Adjust brightness if image is too dark or too bright.
    Improves detection in poor lighting conditions.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    
    # Convert to LAB and check L channel (lightness)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Calculate mean lightness
    mean_l = np.mean(l)
    
    # If too dark (mean < 100), brighten
    if mean_l < 100:
        l = cv2.add(l, int((100 - mean_l) * 0.5))
    # If too bright (mean > 200), darken
    elif mean_l > 200:
        l = cv2.subtract(l, int((mean_l - 200) * 0.5))
    
    lab_adjusted = cv2.merge([l, a, b])
    adjusted = cv2.cvtColor(lab_adjusted, cv2.COLOR_LAB2BGR)
    
    return adjusted

def sharpen_image(img_bgr):
    """
    Apply light sharpening to improve edge detection.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    
    # Light sharpening kernel
    kernel = np.array([[-0.1, -0.1, -0.1],
                       [-0.1,  1.8, -0.1],
                       [-0.1, -0.1, -0.1]])
    
    sharpened = cv2.filter2D(img_bgr, -1, kernel)
    return sharpened

def preprocess_for_detection(img_bgr, enable_enhancement=True):
    """
    Main preprocessing function for object detection.
    Applies multiple enhancement techniques if enabled.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    
    if not enable_enhancement:
        return img_bgr
    
    # Apply enhancements in sequence
    enhanced = img_bgr.copy()
    
    # 1. Adaptive brightness adjustment
    enhanced = adaptive_brightness(enhanced)
    
    # 2. Contrast and histogram equalization
    enhanced = enhance_image(enhanced)
    
    # 3. Light sharpening (disabled by default - can cause artifacts)
    # enhanced = sharpen_image(enhanced)
    
    return enhanced

def simple_enhance(img_bgr):
    """
    Lightweight enhancement for real-time use.
    Faster than full enhancement but still improves detection.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    
    # Simple contrast and brightness adjustment
    enhanced = cv2.convertScaleAbs(img_bgr, alpha=1.1, beta=5)
    
    return enhanced


def assess_image_quality(img_bgr):
    """
    Assess image quality to determine if confidence threshold should be adjusted.
    Returns a quality score (0.0-1.0) where:
    - 1.0 = excellent quality (can use lower thresholds)
    - 0.5 = average quality (normal thresholds)
    - 0.0 = poor quality (should use higher thresholds)
    
    Based on research: image quality affects detection reliability.
    """
    if img_bgr is None or img_bgr.size == 0:
        return 0.5  # Default to average if can't assess
    
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. Brightness analysis (optimal: 100-200 mean)
    mean_brightness = np.mean(gray)
    if mean_brightness < 50:
        brightness_score = 0.3  # Too dark
    elif mean_brightness > 230:
        brightness_score = 0.3  # Too bright
    elif 100 <= mean_brightness <= 200:
        brightness_score = 1.0  # Optimal
    else:
        # Gradual decrease from optimal
        brightness_score = 1.0 - abs(mean_brightness - 150) / 150.0 * 0.7
    
    # 2. Contrast analysis (higher std = better contrast)
    std_brightness = np.std(gray)
    if std_brightness < 20:
        contrast_score = 0.3  # Low contrast
    elif std_brightness > 60:
        contrast_score = 1.0  # Excellent contrast
    else:
        # Linear interpolation
        contrast_score = 0.3 + (std_brightness - 20) / 40.0 * 0.7
    
    # 3. Blur detection using Laplacian variance
    # Lower variance = more blur
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 100:
        sharpness_score = 0.3  # Blurry
    elif laplacian_var > 500:
        sharpness_score = 1.0  # Very sharp
    else:
        # Linear interpolation
        sharpness_score = 0.3 + (laplacian_var - 100) / 400.0 * 0.7
    
    # Weighted average (brightness and contrast more important)
    quality_score = (brightness_score * 0.4 + contrast_score * 0.4 + sharpness_score * 0.2)
    
    return max(0.0, min(1.0, quality_score))


def get_adaptive_confidence(base_confidence, img_bgr):
    """
    Adjust confidence threshold based on image quality.
    Research shows: poor quality images need higher thresholds to reduce false positives.
    
    Args:
        base_confidence: Base confidence threshold (e.g., 0.25)
        img_bgr: Input image for quality assessment
    
    Returns:
        Adjusted confidence threshold
    """
    quality = assess_image_quality(img_bgr)
    
    # Adjust threshold:
    # - High quality (1.0): can use lower threshold (multiply by 0.9)
    # - Low quality (0.0): need higher threshold (multiply by 1.3)
    # - Average quality (0.5): no change (multiply by 1.0)
    
    adjustment_factor = 0.9 + (1.0 - quality) * 0.4  # Range: 0.9 to 1.3
    adjusted_confidence = base_confidence * adjustment_factor
    
    # Clamp to reasonable range
    return max(0.15, min(0.5, adjusted_confidence))

