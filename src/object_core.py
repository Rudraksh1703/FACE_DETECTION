# Object Detection Core System
# General purpose YOLO-based object detection for 80 COCO classes

import os
import time
import json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from .config import Config

class ObjectDetectionEngine:
    """
    General object detection engine using YOLO
    Can detect 80 different object classes from the COCO dataset
    """
    
    def __init__(self):
        """Initialize YOLO model and class definitions"""
        
        # Load YOLO model (using small version for better accuracy)
        self.model = YOLO('yolov8s.pt')
        
        # COCO dataset class names (80 classes)
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
            'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
            'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
            'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
            'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
            'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
            'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
            'toothbrush'
        ]
        
        # Color coding for different object categories
        self.category_colors = {
            'animals': (0, 255, 0),      # Green
            'vehicles': (255, 0, 0),     # Red
            'people': (0, 0, 255),       # Blue
            'objects': (255, 255, 0),    # Yellow
            'food': (255, 0, 255),       # Magenta
            'furniture': (0, 255, 255),  # Cyan
            'electronics': (128, 0, 128) # Purple
        }
        
        # Category mapping
        self.object_categories = {
            'person': 'people',
            'bicycle': 'vehicles', 'car': 'vehicles', 'motorcycle': 'vehicles',
            'airplane': 'vehicles', 'bus': 'vehicles', 'train': 'vehicles', 'truck': 'vehicles',
            'boat': 'vehicles',
            'bird': 'animals', 'cat': 'animals', 'dog': 'animals', 'horse': 'animals',
            'sheep': 'animals', 'cow': 'animals', 'elephant': 'animals', 'bear': 'animals',
            'zebra': 'animals', 'giraffe': 'animals',
            'banana': 'food', 'apple': 'food', 'sandwich': 'food', 'orange': 'food',
            'broccoli': 'food', 'carrot': 'food', 'hot dog': 'food', 'pizza': 'food',
            'donut': 'food', 'cake': 'food',
            'chair': 'furniture', 'couch': 'furniture', 'bed': 'furniture',
            'dining table': 'furniture', 'toilet': 'furniture',
            'tv': 'electronics', 'laptop': 'electronics', 'mouse': 'electronics',
            'remote': 'electronics', 'keyboard': 'electronics', 'cell phone': 'electronics',
            'microwave': 'electronics', 'oven': 'electronics'
        }
        
        print("Object detection engine initialized with 80 COCO classes")
    
    def detect_objects(self, image_path, conf_threshold=0.4, save_results=True):
        """
        Detect objects in image with enhanced accuracy filtering and comprehensive result saving
        
        Args:
            image_path: Path to input image
            conf_threshold: Base confidence threshold
            save_results: Whether to save comprehensive results
            
        Returns:
            Dictionary with detection results and saved file paths
        """
        
        # Load and validate image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        
        start_time = time.time()
        
        # Run YOLO detection with Non-Maximum Suppression
        results = self.model(image, conf=conf_threshold, iou=0.5)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract detection data
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = self.class_names[class_id]
                    
                    # Calculate detection metrics
                    detection_width = x2 - x1
                    detection_height = y2 - y1
                    detection_area = detection_width * detection_height
                    image_area = image.shape[0] * image.shape[1]
                    area_ratio = detection_area / image_area
                    
                    # Apply class-specific confidence thresholds
                    class_thresholds = {
                        'person': 0.5,    # Higher threshold for people
                        'bottle': 0.6,    # Bottles often confused
                        'donut': 0.7,     # Food items need high confidence
                        'cup': 0.65,      # Small objects need higher confidence
                        'cell phone': 0.6,
                        'remote': 0.65
                    }
                    
                    required_conf = class_thresholds.get(class_name, conf_threshold)
                    
                    # Filter detections based on multiple criteria
                    if (confidence >= required_conf and 
                        area_ratio >= 0.001 and  # At least 0.1% of image
                        detection_width >= 20 and detection_height >= 20):  # Minimum size
                        
                        # Aspect ratio validation for realistic shapes
                        aspect_ratio = detection_width / detection_height
                        if 0.1 <= aspect_ratio <= 10:  # Reasonable aspect ratios
                            
                            # Get category and color
                            category = self.object_categories.get(class_name, 'objects')
                            color = self.category_colors.get(category, (128, 128, 128))
                            
                            detection = {
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': float(confidence),
                                'class_name': str(class_name),
                                'class_id': int(class_id),
                                'category': str(category),
                                'color': [int(c) for c in color],
                                'area_ratio': float(area_ratio),
                                'aspect_ratio': float(aspect_ratio)
                            }
                            detections.append(detection)
        
        processing_time = time.time() - start_time
        
        # Prepare comprehensive result data
        result_data = {
            "objects": detections,
            "total_objects": len(detections),
            "processing_time": float(processing_time),
            "image_info": {
                "path": str(image_path),
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
                "total_pixels": int(image.shape[0] * image.shape[1])
            },
            "detection_summary": self._generate_detection_summary(detections)
        }
        
        # Save comprehensive results if requested
        saved_files = {}
        if save_results:
            saved_files = Config.save_detection_results(
                image_path=image_path,
                detections=detections,
                detection_type="object",
                save_annotated=True
            )
        
        return {
            "detection_results": result_data,
            "saved_files": saved_files
        }
    
    def _generate_detection_summary(self, detections):
        """Generate summary statistics for detected objects"""
        if not detections:
            return {"classes_detected": [], "categories": [], "confidence_range": [0, 0], "average_confidence": 0}
        
        classes = list(set(obj.get('class_name', 'unknown') for obj in detections))
        categories = list(set(obj.get('category', 'objects') for obj in detections))
        confidences = [obj.get('confidence', 0) for obj in detections]
        
        return {
            "classes_detected": classes,
            "categories": categories,
            "confidence_range": [round(min(confidences), 3), round(max(confidences), 3)],
            "average_confidence": round(sum(confidences) / len(confidences), 3),
            "class_distribution": {cls: sum(1 for obj in detections if obj.get('class_name') == cls) for cls in classes},
            "category_distribution": {cat: sum(1 for obj in detections if obj.get('category') == cat) for cat in categories}
        }
    
    def save_annotated_image(self, image_path, detections, output_dir):
        """Legacy method - kept for backward compatibility"""
        
        image = cv2.imread(image_path)
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            color = detection['color']
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            label = f"{class_name}: {confidence:.2f}"
            
            # Calculate text size and position
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 1
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
            
            # Position text above bounding box
            text_x = x1
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            
            # Draw text background for better visibility
            cv2.rectangle(image, 
                         (text_x, text_y - text_size[1] - 5),
                         (text_x + text_size[0] + 5, text_y + 5),
                         color, -1)
            
            # Draw text
            cv2.putText(image, label, (text_x + 2, text_y - 2),
                       font, font_scale, (255, 255, 255), thickness)
        
        # Save annotated image
        output_filename = f"object_detected_{Path(image_path).stem}.jpg"
        output_path = Path(output_dir) / output_filename
        cv2.imwrite(str(output_path), image)
        return output_filename
