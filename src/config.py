# Configuration Settings for Face Detection Project
# Central configuration file for all project components

from pathlib import Path
import torch
import json
import cv2
import numpy as np
from datetime import datetime
import os

class Config:
    """
    Central configuration class for the face detection project
    Contains all settings, paths, and parameters used across the application
    """
    
    # Project structure paths
    PROJECT_ROOT = Path(__file__).parent.parent.absolute()
    DATA_DIR = PROJECT_ROOT / "data"
    MODELS_DIR = PROJECT_ROOT / "models"
    RESULTS_DIR = PROJECT_ROOT / "results"
    LOGS_DIR = PROJECT_ROOT / "logs"
    UPLOAD_DIR = PROJECT_ROOT / "uploads"
    TEMPLATES_DIR = PROJECT_ROOT / "templates"
    
    # Result subdirectories
    FACE_RESULTS_DIR = RESULTS_DIR / "face_detection"
    OBJECT_RESULTS_DIR = RESULTS_DIR / "object_detection"
    ANNOTATED_IMAGES_DIR = RESULTS_DIR / "annotated_images"
    METADATA_DIR = RESULTS_DIR / "metadata"
    STATISTICS_DIR = RESULTS_DIR / "statistics"
    
    # Model configuration
    MODEL_NAME = "yolov8n.pt"        # YOLO model variant (n=nano, s=small, m=medium, l=large, x=extra-large)
    INPUT_SIZE = 640                 # Standard input size for YOLO models
    NUM_CLASSES = 1                  # Number of classes for face detection (just "face")
    
    # Training parameters
    EPOCHS = 100                     # Maximum training epochs
    BATCH_SIZE = 16                  # Batch size for training
    LEARNING_RATE = 0.01             # Initial learning rate
    PATIENCE = 20                    # Early stopping patience
    WEIGHT_DECAY = 0.0005            # L2 regularization factor
    
    # Detection thresholds
    CONFIDENCE_THRESHOLD = 0.15      # Minimum confidence for object detection
    IOU_THRESHOLD = 0.45             # IoU threshold for Non-Maximum Suppression
    PERSON_CONFIDENCE = 0.3          # Confidence threshold for person detection
    
    # Face detection specific thresholds
    MTCNN_THRESHOLD = 0.95           # High threshold for MTCNN (most accurate)
    MEDIAPIPE_THRESHOLD = 0.8        # Moderate threshold for MediaPipe
    OPENCV_THRESHOLD = 0.85          # Threshold for OpenCV Haar cascades
    
    # Validation parameters
    MIN_FACE_SIZE = 30               # Minimum face size in pixels
    MAX_FACE_RATIO = 0.8             # Maximum face size relative to person
    MIN_ASPECT_RATIO = 0.6           # Minimum face aspect ratio
    MAX_ASPECT_RATIO = 1.4           # Maximum face aspect ratio
    FACE_REGION_RATIO = 0.6          # Focus on upper 60% of person for face search
    
    # Hardware configuration
    DEVICE = "auto"                  # Device selection: "auto", "cpu", "cuda", "mps"
    WORKERS = 4                      # Number of CPU workers for data loading
    
    # Web application settings
    FLASK_HOST = "0.0.0.0"           # Flask host address
    FLASK_PORT_FACE = 5002           # Port for face detection app
    FLASK_PORT_OBJECT = 5003         # Port for object detection app
    FLASK_PORT_ENHANCED = 5001       # Port for enhanced pipeline app
    MAX_UPLOAD_SIZE = 16 * 1024 * 1024  # 16MB upload limit
    
    # File format settings
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
    IMAGE_QUALITY = 95               # JPEG quality for saved images
    
    # Logging configuration
    LOG_LEVEL = "INFO"               # Logging level
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    MAX_LOG_FILES = 10               # Maximum number of log files to keep
    
    # Performance settings
    ENABLE_GPU = True                # Enable GPU acceleration if available
    MEMORY_FRACTION = 0.8            # GPU memory fraction to use
    PREFETCH_FACTOR = 2              # Data loading prefetch factor
    
    @classmethod
    def get_device(cls):
        """
        Automatically detect and return the best available device
        Priority: CUDA > MPS (Apple Silicon) > CPU
        """
        if cls.DEVICE == "auto":
            if torch.cuda.is_available() and cls.ENABLE_GPU:
                return torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and cls.ENABLE_GPU:
                return torch.device("mps")
            else:
                return torch.device("cpu")
        else:
            return torch.device(cls.DEVICE)
    
    @classmethod
    def create_directories(cls):
        """Create all necessary project directories"""
        directories = [
            cls.DATA_DIR,
            cls.MODELS_DIR,
            cls.RESULTS_DIR,
            cls.LOGS_DIR,
            cls.UPLOAD_DIR,
            cls.TEMPLATES_DIR,
            cls.FACE_RESULTS_DIR,
            cls.OBJECT_RESULTS_DIR,
            cls.ANNOTATED_IMAGES_DIR,
            cls.METADATA_DIR,
            cls.STATISTICS_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_model_path(cls, model_name=None):
        """Get full path to model file"""
        if model_name is None:
            model_name = cls.MODEL_NAME
        return cls.MODELS_DIR / model_name
    
    @classmethod
    def get_log_path(cls, log_name):
        """Get full path to log file"""
        return cls.LOGS_DIR / log_name
    
    @classmethod
    def validate_config(cls):
        """Validate configuration settings"""
        errors = []
        
        # Validate thresholds
        if not 0 <= cls.CONFIDENCE_THRESHOLD <= 1:
            errors.append("CONFIDENCE_THRESHOLD must be between 0 and 1")
        
        if not 0 <= cls.IOU_THRESHOLD <= 1:
            errors.append("IOU_THRESHOLD must be between 0 and 1")
        
        # Validate batch size
        if cls.BATCH_SIZE <= 0:
            errors.append("BATCH_SIZE must be positive")
        
        # Validate learning rate
        if cls.LEARNING_RATE <= 0:
            errors.append("LEARNING_RATE must be positive")
        
        # Validate aspect ratios
        if cls.MIN_ASPECT_RATIO >= cls.MAX_ASPECT_RATIO:
            errors.append("MIN_ASPECT_RATIO must be less than MAX_ASPECT_RATIO")
        
        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(errors))
        
        return True
    
    @classmethod
    def save_detection_results(cls, image_path, detections, detection_type="face", save_annotated=True):
        """
        Save comprehensive detection results including metadata and annotated images
        
        Args:
            image_path: Path to original image
            detections: List of detection results
            detection_type: Type of detection ("face" or "object")
            save_annotated: Whether to save annotated image
            
        Returns:
            Dictionary with saved file paths
        """
        cls.create_directories()
        
        # Generate unique result ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_name = Path(image_path).stem
        result_id = f"{image_name}_{timestamp}"
        
        # Prepare result data
        result_data = {
            "result_id": result_id,
            "timestamp": datetime.now().isoformat(),
            "original_image": str(image_path),
            "detection_type": detection_type,
            "total_detections": len(detections),
            "detections": detections,
            "processing_info": {
                "image_size": cls._get_image_size(image_path),
                "detection_methods": cls._extract_detection_methods(detections),
                "confidence_stats": cls._calculate_confidence_stats(detections)
            }
        }
        
        saved_files = {}
        
        # Save JSON metadata
        metadata_file = cls.METADATA_DIR / f"{result_id}_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(result_data, f, indent=2, default=str)
        saved_files['metadata'] = str(metadata_file)
        
        # Save annotated image if requested
        if save_annotated:
            annotated_path = cls._save_annotated_image(image_path, detections, result_id, detection_type)
            saved_files['annotated_image'] = annotated_path
        
        # Save detection-specific results
        if detection_type == "face":
            face_results_file = cls.FACE_RESULTS_DIR / f"{result_id}_faces.json"
            cls._save_face_specific_results(detections, face_results_file)
            saved_files['face_results'] = str(face_results_file)
        elif detection_type == "object":
            object_results_file = cls.OBJECT_RESULTS_DIR / f"{result_id}_objects.json"
            cls._save_object_specific_results(detections, object_results_file)
            saved_files['object_results'] = str(object_results_file)
        
        # Update statistics
        cls._update_detection_statistics(detection_type, len(detections))
        
        return saved_files
    
    @classmethod
    def _get_image_size(cls, image_path):
        """Get image dimensions"""
        try:
            image = cv2.imread(str(image_path))
            if image is not None:
                height, width = image.shape[:2]
                return {"width": width, "height": height}
        except Exception:
            pass
        return {"width": 0, "height": 0}
    
    @classmethod
    def _extract_detection_methods(cls, detections):
        """Extract unique detection methods used"""
        methods = set()
        for detection in detections:
            if 'method' in detection:
                methods.add(detection['method'])
        return list(methods)
    
    @classmethod
    def _calculate_confidence_stats(cls, detections):
        """Calculate confidence statistics"""
        if not detections:
            return {"min": 0, "max": 0, "mean": 0, "count": 0}
        
        confidences = [d.get('confidence', 0) for d in detections]
        return {
            "min": round(min(confidences), 3),
            "max": round(max(confidences), 3),
            "mean": round(sum(confidences) / len(confidences), 3),
            "count": len(confidences)
        }
    
    @classmethod
    def _save_annotated_image(cls, image_path, detections, result_id, detection_type):
        """Save image with detection annotations"""
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                return None
            
            # Color schemes for different detection types
            colors = {
                "face": (0, 255, 0),      # Green for faces
                "object": (255, 0, 0),    # Red for objects
                "person": (0, 0, 255)     # Blue for persons
            }
            
            default_color = colors.get(detection_type, (128, 128, 128))
            
            # Draw bounding boxes and labels
            for detection in detections:
                if 'bbox' in detection:
                    x1, y1, x2, y2 = detection['bbox']
                    confidence = detection.get('confidence', 0)
                    method = detection.get('method', detection_type)
                    color = detection.get('color', default_color)
                    
                    # Draw bounding box
                    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    
                    # Prepare label
                    label = f"{method}: {confidence:.2f}"
                    if 'class_name' in detection:
                        label = f"{detection['class_name']}: {confidence:.2f}"
                    
                    # Draw label background
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    thickness = 1
                    text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
                    
                    # Position label
                    text_x = int(x1)
                    text_y = int(y1) - 10 if y1 - 10 > 10 else int(y1) + 20
                    
                    # Draw text background
                    cv2.rectangle(image, 
                                (text_x, text_y - text_size[1] - 5),
                                (text_x + text_size[0] + 5, text_y + 5),
                                color, -1)
                    
                    # Draw text
                    cv2.putText(image, label, (text_x + 2, text_y - 2),
                              font, font_scale, (255, 255, 255), thickness)
            
            # Save annotated image
            output_path = cls.ANNOTATED_IMAGES_DIR / f"{result_id}_annotated.jpg"
            cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, cls.IMAGE_QUALITY])
            return str(output_path)
            
        except Exception as e:
            print(f"Error saving annotated image: {e}")
            return None
    
    @classmethod
    def _save_face_specific_results(cls, detections, output_file):
        """Save face-specific analysis results"""
        face_analysis = {
            "total_faces": len(detections),
            "detection_methods": {},
            "size_distribution": {"small": 0, "medium": 0, "large": 0},
            "confidence_levels": {"high": 0, "medium": 0, "low": 0},
            "face_details": []
        }
        
        for detection in detections:
            # Method distribution
            method = detection.get('method', 'unknown')
            face_analysis["detection_methods"][method] = face_analysis["detection_methods"].get(method, 0) + 1
            
            # Size distribution
            if 'bbox' in detection:
                x1, y1, x2, y2 = detection['bbox']
                area = (x2 - x1) * (y2 - y1)
                if area < 2500:  # < 50x50
                    face_analysis["size_distribution"]["small"] += 1
                elif area < 10000:  # < 100x100
                    face_analysis["size_distribution"]["medium"] += 1
                else:
                    face_analysis["size_distribution"]["large"] += 1
            
            # Confidence levels
            confidence = detection.get('confidence', 0)
            if confidence >= 0.9:
                face_analysis["confidence_levels"]["high"] += 1
            elif confidence >= 0.7:
                face_analysis["confidence_levels"]["medium"] += 1
            else:
                face_analysis["confidence_levels"]["low"] += 1
            
            # Detailed face info
            face_info = {
                "bbox": detection.get('bbox', []),
                "confidence": detection.get('confidence', 0),
                "method": method,
                "area": area if 'bbox' in detection else 0
            }
            face_analysis["face_details"].append(face_info)
        
        with open(output_file, 'w') as f:
            json.dump(face_analysis, f, indent=2)
    
    @classmethod
    def _save_object_specific_results(cls, detections, output_file):
        """Save object-specific analysis results"""
        object_analysis = {
            "total_objects": len(detections),
            "class_distribution": {},
            "category_distribution": {},
            "confidence_stats": {},
            "object_details": []
        }
        
        for detection in detections:
            # Class distribution
            class_name = detection.get('class_name', 'unknown')
            object_analysis["class_distribution"][class_name] = object_analysis["class_distribution"].get(class_name, 0) + 1
            
            # Category distribution
            category = detection.get('category', 'objects')
            object_analysis["category_distribution"][category] = object_analysis["category_distribution"].get(category, 0) + 1
            
            # Detailed object info
            object_info = {
                "class_name": class_name,
                "category": category,
                "bbox": detection.get('bbox', []),
                "confidence": detection.get('confidence', 0),
                "area_ratio": detection.get('area_ratio', 0),
                "aspect_ratio": detection.get('aspect_ratio', 0)
            }
            object_analysis["object_details"].append(object_info)
        
        with open(output_file, 'w') as f:
            json.dump(object_analysis, f, indent=2)
    
    @classmethod
    def _update_detection_statistics(cls, detection_type, count):
        """Update overall detection statistics"""
        stats_file = cls.STATISTICS_DIR / "detection_stats.json"
        
        # Load existing stats
        stats = {"face_detection": {"total_runs": 0, "total_detections": 0}, 
                "object_detection": {"total_runs": 0, "total_detections": 0}}
        
        if stats_file.exists():
            try:
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
            except Exception:
                pass
        
        # Update stats
        if detection_type not in stats:
            stats[detection_type] = {"total_runs": 0, "total_detections": 0}
        
        stats[detection_type]["total_runs"] += 1
        stats[detection_type]["total_detections"] += count
        stats["last_updated"] = datetime.now().isoformat()
        
        # Save updated stats
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
    
    @classmethod
    def get_detection_statistics(cls):
        """Get overall detection statistics"""
        stats_file = cls.STATISTICS_DIR / "detection_stats.json"
        
        if stats_file.exists():
            try:
                with open(stats_file, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        
        return {"face_detection": {"total_runs": 0, "total_detections": 0}, 
                "object_detection": {"total_runs": 0, "total_detections": 0}}
    
    @classmethod
    def list_saved_results(cls, detection_type=None, limit=None):
        """List all saved detection results"""
        results = []
        
        # Search in metadata directory
        if cls.METADATA_DIR.exists():
            for metadata_file in cls.METADATA_DIR.glob("*_metadata.json"):
                try:
                    with open(metadata_file, 'r') as f:
                        data = json.load(f)
                        if detection_type is None or data.get('detection_type') == detection_type:
                            results.append({
                                "result_id": data.get('result_id'),
                                "timestamp": data.get('timestamp'),
                                "detection_type": data.get('detection_type'),
                                "total_detections": data.get('total_detections', 0),
                                "metadata_file": str(metadata_file)
                            })
                except Exception:
                    continue
        
        # Sort by timestamp (newest first)
        results.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
        
        if limit:
            results = results[:limit]
        
        return results

# Development vs Production configurations
class DevelopmentConfig(Config):
    """Development-specific configuration"""
    DEBUG = True
    LOG_LEVEL = "DEBUG"
    CONFIDENCE_THRESHOLD = 0.1  # Lower threshold for development testing

class ProductionConfig(Config):
    """Production-specific configuration"""
    DEBUG = False
    LOG_LEVEL = "WARNING"
    CONFIDENCE_THRESHOLD = 0.25  # Higher threshold for production

# Default configuration
DefaultConfig = Config

# Validate configuration on import
if __name__ == "__main__":
    Config.validate_config()
    Config.create_directories()
    print("Configuration validated successfully")
    print(f"Device: {Config.get_device()}")
    print(f"Model path: {Config.get_model_path()}")
