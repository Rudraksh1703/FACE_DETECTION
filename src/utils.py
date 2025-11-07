# Utility Functions for Face Detection Project
# Common helper functions used across the application

import os
import time
import logging
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import json

def setup_logging(log_level: str = "INFO", log_file: str = None) -> logging.Logger:
    """
    Set up comprehensive logging system for debugging and monitoring
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        
    Returns:
        Configured logger instance
    """
    
    # Create timestamp for unique log files
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"face_detection_{timestamp}.log"
    
    # Configure logging format
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Set up both console and file logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(),              # Console output
            logging.FileHandler(log_file)         # File output
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized - Level: {log_level}, File: {log_file}")
    
    return logger

def validate_image_file(file_path: str) -> bool:
    """
    Validate if file is a valid image
    
    Args:
        file_path: Path to image file
        
    Returns:
        True if valid image, False otherwise
    """
    try:
        # Check if file exists
        if not os.path.exists(file_path):
            return False
        
        # Try to load image with OpenCV
        image = cv2.imread(file_path)
        if image is None:
            return False
        
        # Check if image has valid dimensions
        height, width = image.shape[:2]
        if height <= 0 or width <= 0:
            return False
        
        return True
        
    except Exception:
        return False

def draw_bounding_boxes(image: np.ndarray, 
                       boxes: List[List[int]], 
                       labels: Optional[List[str]] = None, 
                       scores: Optional[List[float]] = None, 
                       colors: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
    """
    Draw bounding boxes on image with labels and confidence scores
    
    Args:
        image: Input image as numpy array
        boxes: List of bounding boxes [x1, y1, x2, y2]
        labels: Optional labels for each box
        scores: Optional confidence scores
        colors: Optional colors for each box (BGR format)
        
    Returns:
        Image with drawn bounding boxes
    """
    
    image_copy = image.copy()
    
    # Default color if none provided
    default_color = (0, 255, 0)  # Green
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        
        # Get color for this box
        if colors and i < len(colors):
            color = colors[i]
        else:
            color = default_color
        
        # Draw rectangle around detected object
        cv2.rectangle(image_copy, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label text
        label_text = ""
        if labels and i < len(labels):
            label_text += labels[i]
        if scores and i < len(scores):
            if label_text:
                label_text += f": {scores[i]:.2f}"
            else:
                label_text = f"{scores[i]:.2f}"
        
        # Draw label if we have text
        if label_text:
            # Calculate text position (above the box)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 1
            text_size = cv2.getTextSize(label_text, font, font_scale, thickness)[0]
            
            text_x = x1
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            
            # Draw text background for better visibility
            cv2.rectangle(image_copy, 
                         (text_x, text_y - text_size[1] - 5),
                         (text_x + text_size[0] + 5, text_y + 5),
                         color, -1)
            
            # Draw the text
            cv2.putText(image_copy, label_text, (text_x + 2, text_y - 2),
                       font, font_scale, (255, 255, 255), thickness)
    
    return image_copy

def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes
    
    IoU measures overlap between boxes:
    - IoU = 1.0 means perfect overlap
    - IoU = 0.0 means no overlap
    - IoU > 0.5 usually indicates same object detected twice
    
    Args:
        box1: First bounding box [x1, y1, x2, y2]
        box2: Second bounding box [x1, y1, x2, y2]
        
    Returns:
        IoU value between 0.0 and 1.0
    """
    
    # Find intersection coordinates
    x1_inter = max(box1[0], box2[0])  # Left edge of intersection
    y1_inter = max(box1[1], box2[1])  # Top edge of intersection
    x2_inter = min(box1[2], box2[2])  # Right edge of intersection
    y2_inter = min(box1[3], box2[3])  # Bottom edge of intersection
    
    # Check if boxes actually intersect
    if x2_inter <= x1_inter or y2_inter <= y1_inter:
        return 0.0  # No intersection
    
    # Calculate areas
    intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - intersection_area
    
    # Return IoU ratio
    return intersection_area / union_area if union_area > 0 else 0.0

def non_max_suppression(boxes: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
    """
    Apply Non-Maximum Suppression to remove duplicate detections
    
    Args:
        boxes: List of detection dictionaries with 'bbox' and 'confidence' keys
        iou_threshold: IoU threshold for considering boxes as duplicates
        
    Returns:
        Filtered list of boxes with duplicates removed
    """
    
    if len(boxes) == 0:
        return []
    
    # Sort boxes by confidence (highest first)
    boxes = sorted(boxes, key=lambda x: x['confidence'], reverse=True)
    
    keep = []
    
    while boxes:
        # Take the box with highest confidence
        current_box = boxes.pop(0)
        keep.append(current_box)
        
        # Remove boxes with high IoU overlap
        remaining_boxes = []
        for box in boxes:
            iou = calculate_iou(current_box['bbox'], box['bbox'])
            if iou <= iou_threshold:
                remaining_boxes.append(box)
        
        boxes = remaining_boxes
    
    return keep

def resize_image_with_aspect_ratio(image: np.ndarray, 
                                  target_size: int, 
                                  interpolation: int = cv2.INTER_LINEAR) -> Tuple[np.ndarray, float]:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: Input image
        target_size: Target size for the longer dimension
        interpolation: OpenCV interpolation method
        
    Returns:
        Tuple of (resized_image, scale_factor)
    """
    
    height, width = image.shape[:2]
    
    # Calculate scale factor
    if width > height:
        scale = target_size / width
        new_width = target_size
        new_height = int(height * scale)
    else:
        scale = target_size / height
        new_height = target_size
        new_width = int(width * scale)
    
    # Resize image
    resized_image = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    
    return resized_image, scale

def create_directory_structure(base_path: str) -> Dict[str, str]:
    """
    Create standard directory structure for the project
    
    Args:
        base_path: Base project directory path
        
    Returns:
        Dictionary mapping directory names to paths
    """
    
    base_path = Path(base_path)
    
    directories = {
        'data': base_path / 'data',
        'models': base_path / 'models',
        'results': base_path / 'results',
        'logs': base_path / 'logs',
        'uploads': base_path / 'uploads',
        'templates': base_path / 'templates',
        'static': base_path / 'static'
    }
    
    # Create directories
    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
    
    # Convert paths to strings for return
    return {name: str(path) for name, path in directories.items()}

def save_detection_results(results: Dict, output_path: str) -> None:
    """
    Save detection results to JSON file
    
    Args:
        results: Detection results dictionary
        output_path: Path to save JSON file
    """
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        return obj
    
    # Deep convert all numpy objects
    def deep_convert(obj):
        if isinstance(obj, dict):
            return {key: deep_convert(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [deep_convert(item) for item in obj]
        else:
            return convert_numpy(obj)
    
    converted_results = deep_convert(results)
    
    # Save to JSON file
    with open(output_path, 'w') as f:
        json.dump(converted_results, f, indent=2, default=str)

def load_detection_results(input_path: str) -> Dict:
    """
    Load detection results from JSON file
    
    Args:
        input_path: Path to JSON file
        
    Returns:
        Detection results dictionary
    """
    
    with open(input_path, 'r') as f:
        results = json.load(f)
    
    return results

def get_image_info(image_path: str) -> Dict:
    """
    Get basic information about an image file
    
    Args:
        image_path: Path to image file
        
    Returns:
        Dictionary with image information
    """
    
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return {'error': 'Could not load image'}
        
        # Get basic info
        height, width, channels = image.shape
        file_size = os.path.getsize(image_path)
        
        # Get file extension
        file_ext = Path(image_path).suffix.lower()
        
        return {
            'width': width,
            'height': height,
            'channels': channels,
            'file_size': file_size,
            'file_extension': file_ext,
            'aspect_ratio': width / height,
            'megapixels': (width * height) / 1000000
        }
        
    except Exception as e:
        return {'error': str(e)}

def benchmark_detection_speed(detection_function, image_path: str, num_runs: int = 5) -> Dict:
    """
    Benchmark detection speed
    
    Args:
        detection_function: Function to benchmark
        image_path: Path to test image
        num_runs: Number of runs for averaging
        
    Returns:
        Timing statistics
    """
    
    times = []
    
    for _ in range(num_runs):
        start_time = time.time()
        try:
            detection_function(image_path)
            end_time = time.time()
            times.append(end_time - start_time)
        except Exception as e:
            return {'error': str(e)}
    
    return {
        'num_runs': num_runs,
        'times': times,
        'average_time': np.mean(times),
        'min_time': np.min(times),
        'max_time': np.max(times),
        'std_time': np.std(times)
    }

# Example usage and testing
if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test IoU calculation
    box1 = [10, 10, 50, 50]
    box2 = [30, 30, 70, 70]
    iou = calculate_iou(box1, box2)
    print(f"IoU between {box1} and {box2}: {iou:.3f}")
    
    # Test directory creation
    dirs = create_directory_structure("test_project")
    print(f"Created directories: {list(dirs.keys())}")
    
    print("Utility functions test completed!")
