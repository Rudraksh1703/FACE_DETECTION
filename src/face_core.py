# Face Detection Core System
# Advanced multi-method face detection with person-first pipeline

import os
import time
import json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
import mediapipe as mp
import face_recognition
from facenet_pytorch import MTCNN
from .config import Config

class FaceDetectionEngine:
    """
    Advanced face detection engine using multiple AI methods
    
    This class implements a cascaded detection pipeline:
    1. Person detection using YOLO
    2. Face detection within person regions using multiple methods
    3. Validation and filtering to eliminate false positives
    """
    
    def __init__(self):
        """Initialize all detection models and components"""
        
        # Load YOLO model for person detection
        # We detect persons first, then look for faces within person regions
        self.yolo_model = YOLO('yolov8n.pt')
        
        # Initialize MediaPipe Face Detection
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,  # Short-range model for close faces
            min_detection_confidence=0.7
        )
        
        # Initialize MediaPipe Face Mesh for detailed landmarks
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=10,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize OpenCV Haar Cascade (backup method)
        self.opencv_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Initialize MTCNN (most accurate method)
        self.mtcnn = MTCNN(keep_all=True, device='cpu')
        
        print("Face detection engine initialized successfully")
    
    def detect_faces(self, image_path, confidence_threshold=0.2, save_results=True):
        """
        Main detection pipeline with comprehensive result saving
        
        Args:
            image_path: Path to input image
            confidence_threshold: Minimum confidence for person detection
            save_results: Whether to save annotated results
            
        Returns:
            Dictionary with detection results and saved file paths
        """
        
        # Load and validate image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        original_height, original_width = image.shape[:2]
        start_time = time.time()
        
        # Step 1: Detect persons using YOLO with lower confidence for better recall
        person_results = self.yolo_model(image, conf=0.2, classes=[0])  # class 0 = person
        
        detected_faces = []
        
        # If no persons detected, try direct face detection on whole image
        if len(person_results[0].boxes) == 0:
            print("No persons detected by YOLO, trying direct face detection on whole image")
            # Try face detection on the entire image
            mtcnn_faces = self._detect_faces_mtcnn(image, 0, 0)
            mediapipe_faces = self._detect_faces_mediapipe(image, 0, 0)
            opencv_faces = self._detect_faces_opencv(image, 0, 0)
            
            all_faces = mtcnn_faces + mediapipe_faces + opencv_faces
            
            # Validate faces without person box constraint
            for face in all_faces:
                if self._validate_face_detection_direct(face, original_width, original_height):
                    detected_faces.append(face)
        
        # Step 2: Process each detected person
        for person_box in person_results[0].boxes:
            x1, y1, x2, y2 = map(int, person_box.xyxy[0])
            person_confidence = float(person_box.conf[0])
            
            # Focus on upper 60% of person (where face is located)
            face_search_height = int((y2 - y1) * 0.6)
            face_region_y2 = y1 + face_search_height
            
            # Extract region of interest for face detection
            person_roi = image[y1:face_region_y2, x1:x2]
            
            # Step 3: Apply multiple face detection methods
            mtcnn_faces = self._detect_faces_mtcnn(person_roi, x1, y1)
            mediapipe_faces = self._detect_faces_mediapipe(person_roi, x1, y1)
            opencv_faces = self._detect_faces_opencv(person_roi, x1, y1)
            
            # Combine all detected faces
            all_faces = mtcnn_faces + mediapipe_faces + opencv_faces
            
            # Step 4: Validate each detected face
            validated_faces = []
            for face in all_faces:
                if self._validate_face_detection(face, person_box, original_width, original_height):
                    validated_faces.append(face)
            
            # Step 5: Remove duplicate detections
            unique_faces = self._remove_duplicate_faces(validated_faces)
            detected_faces.extend(unique_faces)
        
        # Final step: Remove duplicates across all detected faces
        detected_faces = self._remove_duplicate_faces(detected_faces)
        
        processing_time = time.time() - start_time
        
        # Prepare comprehensive result data with JSON serializable types
        result_data = {
            "faces": detected_faces,
            "total_faces": len(detected_faces),
            "processing_time": float(processing_time),
            "image_info": {
                "path": str(image_path),
                "width": int(original_width),
                "height": int(original_height),
                "total_pixels": int(original_width * original_height)
            },
            "detection_summary": self._generate_detection_summary(detected_faces)
        }
        
        # Save comprehensive results if requested
        saved_files = {}
        if save_results:
            saved_files = Config.save_detection_results(
                image_path=image_path,
                detections=detected_faces,
                detection_type="face",
                save_annotated=True
            )
        
        return {
            "detection_results": result_data,
            "saved_files": saved_files
        }
    
    def _detect_faces_mtcnn(self, roi, offset_x, offset_y):
        """Detect faces using MTCNN method"""
        faces = []
        try:
            # Convert BGR to RGB for MTCNN
            rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_roi)
            
            # Detect faces
            boxes, probs = self.mtcnn.detect(pil_image)
            
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob > 0.87:  # Balanced confidence threshold for MTCNN
                        x1, y1, x2, y2 = map(int, box)
                        faces.append({
                            'bbox': [int(x1 + offset_x), int(y1 + offset_y), int(x2 + offset_x), int(y2 + offset_y)],
                            'confidence': float(prob),
                            'method': 'MTCNN'
                        })
        except Exception as e:
            print(f"MTCNN detection error: {e}")
        
        return faces
    
    def _detect_faces_mediapipe(self, roi, offset_x, offset_y):
        """Detect faces using MediaPipe method"""
        faces = []
        try:
            # Convert BGR to RGB for MediaPipe
            rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb_roi)
            
            if results.detections:
                h, w = roi.shape[:2]
                for detection in results.detections:
                    if detection.score[0] > 0.65:  # Balanced confidence threshold for MediaPipe
                        bbox = detection.location_data.relative_bounding_box
                        x1 = int(bbox.xmin * w) + offset_x
                        y1 = int(bbox.ymin * h) + offset_y
                        x2 = int((bbox.xmin + bbox.width) * w) + offset_x
                        y2 = int((bbox.ymin + bbox.height) * h) + offset_y
                        
                        faces.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(detection.score[0]),
                            'method': 'MediaPipe'
                        })
        except Exception as e:
            print(f"MediaPipe detection error: {e}")
        
        return faces
    
    def _detect_faces_opencv(self, roi, offset_x, offset_y):
        """Detect faces using OpenCV Haar Cascade method"""
        faces = []
        try:
            # Convert to grayscale for OpenCV
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            face_rects = self.opencv_cascade.detectMultiScale(
                gray_roi, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            for (x, y, w, h) in face_rects:
                faces.append({
                    'bbox': [int(x + offset_x), int(y + offset_y), int(x + w + offset_x), int(y + h + offset_y)],
                    'confidence': float(0.85),  # Fixed confidence for OpenCV
                    'method': 'OpenCV'
                })
        except Exception as e:
            print(f"OpenCV detection error: {e}")
        
        return faces
    
    def _validate_face_detection(self, face, person_box, img_width, img_height):
        """
        Validate if detected region is actually a face
        This prevents false positives like shoulders, hands, pockets, etc.
        """
        
        x1, y1, x2, y2 = face['bbox']
        face_width = x2 - x1
        face_height = y2 - y1
        
        # Rule 1: Minimum size check (faces must be at least 25x25 pixels)
        if face_width < 25 or face_height < 25:
            return False
        
        # Rule 2: Maximum size check (face shouldn't be more than 70% of person)
        person_x1, person_y1, person_x2, person_y2 = person_box.xyxy[0]
        person_width = person_x2 - person_x1
        person_height = person_y2 - person_y1
        
        if face_width > 0.7 * person_width or face_height > 0.7 * person_height:
            return False
        
        # Rule 3: Balanced aspect ratio check (faces are roughly square)
        aspect_ratio = face_width / face_height
        if aspect_ratio < 0.6 or aspect_ratio > 1.6:
            return False
        
        # Rule 4: Position check (face should be in upper 65% of person)
        face_center_y = (y1 + y2) / 2
        person_upper_limit = person_y1 + 0.65 * person_height
        
        if face_center_y > person_upper_limit:
            return False
        
        # Rule 5: Face should be reasonably centered horizontally (more lenient)
        face_center_x = (x1 + x2) / 2
        person_center_x = (person_x1 + person_x2) / 2
        horizontal_deviation = abs(face_center_x - person_center_x)
        max_horizontal_deviation = person_width * 0.4  # Face should be within 40% of person center
        
        if horizontal_deviation > max_horizontal_deviation:
            return False
        
        # Rule 6: Size proportion check (more lenient range)
        face_area = face_width * face_height
        person_area = person_width * person_height
        face_to_person_ratio = face_area / person_area
        
        if face_to_person_ratio < 0.01 or face_to_person_ratio > 0.35:  # Face should be 1-35% of person area
            return False
        
        # Rule 7: Boundary check (face must be within image)
        if x1 < 0 or y1 < 0 or x2 > img_width or y2 > img_height:
            return False
        
        # Rule 8: Confidence-based validation (more lenient)
        confidence = face.get('confidence', 0)
        if confidence < 0.6:  # For low confidence detections, apply stricter rules
            if face_to_person_ratio < 0.03 or aspect_ratio < 0.7 or aspect_ratio > 1.4:
                return False
        
        return True
    
    def _remove_duplicate_faces(self, faces):
        """Remove duplicate face detections using IoU threshold"""
        if len(faces) <= 1:
            return faces
        
        # Sort faces by confidence (highest first)
        faces_sorted = sorted(faces, key=lambda x: x['confidence'], reverse=True)
        unique_faces = []
        
        for face in faces_sorted:
            is_duplicate = False
            for unique_face in unique_faces:
                iou = self._calculate_iou(face['bbox'], unique_face['bbox'])
                # Balanced duplicate removal for overlapping detections
                if iou > 0.4:  # Balanced IoU threshold
                    is_duplicate = True
                    break
                
                # Additional check: if faces are very close, consider them duplicates
                face_center = ((face['bbox'][0] + face['bbox'][2]) / 2, (face['bbox'][1] + face['bbox'][3]) / 2)
                unique_center = ((unique_face['bbox'][0] + unique_face['bbox'][2]) / 2, (unique_face['bbox'][1] + unique_face['bbox'][3]) / 2)
                distance = ((face_center[0] - unique_center[0])**2 + (face_center[1] - unique_center[1])**2)**0.5
                
                # If centers are very close, consider as duplicate
                avg_face_size = (face['bbox'][2] - face['bbox'][0] + face['bbox'][3] - face['bbox'][1]) / 2
                if distance < avg_face_size * 0.5:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_faces.append(face)
        
        return unique_faces
    
    def _calculate_iou(self, box1, box2):
        """Calculate Intersection over Union between two bounding boxes"""
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        if x2_inter <= x1_inter or y2_inter <= y1_inter:
            return 0.0
        
        intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - intersection_area
        
        return intersection_area / union_area if union_area > 0 else 0.0
    
    def _validate_face_detection_direct(self, face, img_width, img_height):
        """
        Validate face detection when no person box is available
        Still strict to prevent false positives on hands, shoulders, etc.
        """
        x1, y1, x2, y2 = face['bbox']
        face_width = x2 - x1
        face_height = y2 - y1
        
        # Rule 1: Minimum size check (faces must be at least 30x30 pixels)
        if face_width < 30 or face_height < 30:
            return False
        
        # Rule 2: Maximum size check (face shouldn't be more than 30% of image)
        if face_width > 0.3 * img_width or face_height > 0.3 * img_height:
            return False
        
        # Rule 3: Stricter aspect ratio check (faces are roughly square)
        aspect_ratio = face_width / face_height
        if not (0.7 <= aspect_ratio <= 1.4):
            return False
        
        # Rule 4: Size consistency check (width and height should be similar)
        size_ratio = min(face_width, face_height) / max(face_width, face_height)
        if size_ratio < 0.6:  # Face should be reasonably square
            return False
        
        # Rule 5: Confidence check for direct detection
        confidence = face.get('confidence', 0)
        if confidence < 0.65:  # Balanced threshold for direct detection
            return False
        
        # Rule 6: Area check (face should have reasonable area)
        face_area = face_width * face_height
        img_area = img_width * img_height
        area_ratio = face_area / img_area
        
        if area_ratio < 0.001 or area_ratio > 0.15:  # Face should be 0.1-15% of image
            return False
        
        # Rule 7: Position check (face should be within image bounds)
        if x1 < 0 or y1 < 0 or x2 > img_width or y2 > img_height:
            return False
        
        return True
    
    def _generate_detection_summary(self, faces):
        """Generate summary statistics for detected faces"""
        if not faces:
            return {"methods_used": [], "confidence_range": [0, 0], "average_confidence": 0}
        
        methods = list(set(face.get('method', 'unknown') for face in faces))
        confidences = [face.get('confidence', 0) for face in faces]
        
        return {
            "methods_used": methods,
            "confidence_range": [float(min(confidences)), float(max(confidences))],
            "average_confidence": float(sum(confidences) / len(confidences)),
            "method_distribution": {str(method): int(sum(1 for f in faces if f.get('method') == method)) for method in methods}
        }
    
    def save_detection_results(self, image, faces, image_path, output_dir):
        """Legacy method - kept for backward compatibility"""
        annotated_image = image.copy()
        
        # Draw bounding boxes for faces
        for face in faces:
            x1, y1, x2, y2 = face['bbox']
            confidence = face['confidence']
            method = face['method']
            
            # Draw green rectangle for face
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add label with confidence and method
            label = f"{method}: {confidence:.2f}"
            cv2.putText(annotated_image, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Save annotated image
        output_filename = f"face_detected_{Path(image_path).stem}.jpg"
        output_path = Path(output_dir) / output_filename
        cv2.imwrite(str(output_path), annotated_image)
        return output_filename
