#!/usr/bin/env python3
"""
Example Usage Script - Comprehensive Result Saving System
Demonstrates how to use the enhanced result saving functionality
"""

import os
import sys
from pathlib import Path

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.face_core import FaceDetectionEngine
from src.object_core import ObjectDetectionEngine
from src.config import Config

def demonstrate_face_detection_results():
    """Demonstrate face detection with comprehensive result saving"""
    print("=" * 60)
    print("FACE DETECTION RESULTS DEMONSTRATION")
    print("=" * 60)
    
    # Initialize face detection engine
    face_engine = FaceDetectionEngine()
    
    # Example image path (you can change this to your test image)
    sample_image = "data/sample_images/face_1.jpg"
    
    if not os.path.exists(sample_image):
        print(f"Sample image not found: {sample_image}")
        print("Please add a test image to the data/sample_images/ directory")
        return
    
    print(f"Processing image: {sample_image}")
    
    # Perform detection with comprehensive result saving
    result = face_engine.detect_faces(sample_image, confidence_threshold=0.2, save_results=True)
    
    # Display results
    detection_results = result['detection_results']
    saved_files = result['saved_files']
    
    print(f"\n📊 DETECTION RESULTS:")
    print(f"   • Total faces detected: {detection_results['total_faces']}")
    print(f"   • Processing time: {detection_results['processing_time']} seconds")
    print(f"   • Image dimensions: {detection_results['image_info']['width']}x{detection_results['image_info']['height']}")
    
    # Show detection summary
    summary = detection_results['detection_summary']
    print(f"\n🔍 DETECTION SUMMARY:")
    print(f"   • Methods used: {', '.join(summary['methods_used'])}")
    print(f"   • Confidence range: {summary['confidence_range'][0]} - {summary['confidence_range'][1]}")
    print(f"   • Average confidence: {summary['average_confidence']}")
    print(f"   • Method distribution: {summary['method_distribution']}")
    
    # Show saved files
    print(f"\n💾 SAVED FILES:")
    for file_type, file_path in saved_files.items():
        if file_path:
            print(f"   • {file_type.replace('_', ' ').title()}: {file_path}")
    
    # Show individual face details
    print(f"\n👤 INDIVIDUAL FACES:")
    for i, face in enumerate(detection_results['faces'], 1):
        bbox = face['bbox']
        print(f"   Face {i}:")
        print(f"     - Method: {face['method']}")
        print(f"     - Confidence: {face['confidence']:.3f}")
        print(f"     - Bounding box: ({bbox[0]}, {bbox[1]}) to ({bbox[2]}, {bbox[3]})")
        print(f"     - Size: {bbox[2]-bbox[0]}x{bbox[3]-bbox[1]} pixels")

def demonstrate_object_detection_results():
    """Demonstrate object detection with comprehensive result saving"""
    print("\n" + "=" * 60)
    print("OBJECT DETECTION RESULTS DEMONSTRATION")
    print("=" * 60)
    
    # Initialize object detection engine
    object_engine = ObjectDetectionEngine()
    
    # Example image path (you can change this to your test image)
    sample_image = "data/sample_images/face_1.jpg"
    
    if not os.path.exists(sample_image):
        print(f"Sample image not found: {sample_image}")
        return
    
    print(f"Processing image: {sample_image}")
    
    # Perform detection with comprehensive result saving
    result = object_engine.detect_objects(sample_image, conf_threshold=0.4, save_results=True)
    
    # Display results
    detection_results = result['detection_results']
    saved_files = result['saved_files']
    
    print(f"\n📊 DETECTION RESULTS:")
    print(f"   • Total objects detected: {detection_results['total_objects']}")
    print(f"   • Processing time: {detection_results['processing_time']} seconds")
    print(f"   • Image dimensions: {detection_results['image_info']['width']}x{detection_results['image_info']['height']}")
    
    # Show detection summary
    summary = detection_results['detection_summary']
    print(f"\n🔍 DETECTION SUMMARY:")
    print(f"   • Classes detected: {', '.join(summary['classes_detected'])}")
    print(f"   • Categories: {', '.join(summary['categories'])}")
    print(f"   • Confidence range: {summary['confidence_range'][0]} - {summary['confidence_range'][1]}")
    print(f"   • Average confidence: {summary['average_confidence']}")
    
    print(f"\n📈 CLASS DISTRIBUTION:")
    for class_name, count in summary['class_distribution'].items():
        print(f"   • {class_name}: {count}")
    
    print(f"\n🏷️ CATEGORY DISTRIBUTION:")
    for category, count in summary['category_distribution'].items():
        print(f"   • {category}: {count}")
    
    # Show saved files
    print(f"\n💾 SAVED FILES:")
    for file_type, file_path in saved_files.items():
        if file_path:
            print(f"   • {file_type.replace('_', ' ').title()}: {file_path}")
    
    # Show individual object details
    print(f"\n🎯 INDIVIDUAL OBJECTS:")
    for i, obj in enumerate(detection_results['objects'], 1):
        bbox = obj['bbox']
        print(f"   Object {i}:")
        print(f"     - Class: {obj['class_name']}")
        print(f"     - Category: {obj['category']}")
        print(f"     - Confidence: {obj['confidence']:.3f}")
        print(f"     - Bounding box: ({bbox[0]}, {bbox[1]}) to ({bbox[2]}, {bbox[3]})")
        print(f"     - Size: {bbox[2]-bbox[0]}x{bbox[3]-bbox[1]} pixels")
        print(f"     - Area ratio: {obj['area_ratio']:.4f}")

def demonstrate_statistics_and_management():
    """Demonstrate statistics and result management functions"""
    print("\n" + "=" * 60)
    print("STATISTICS AND RESULT MANAGEMENT")
    print("=" * 60)
    
    # Get overall detection statistics
    stats = Config.get_detection_statistics()
    print(f"\n📈 OVERALL STATISTICS:")
    print(f"   Face Detection:")
    print(f"     - Total runs: {stats.get('face_detection', {}).get('total_runs', 0)}")
    print(f"     - Total detections: {stats.get('face_detection', {}).get('total_detections', 0)}")
    print(f"   Object Detection:")
    print(f"     - Total runs: {stats.get('object_detection', {}).get('total_runs', 0)}")
    print(f"     - Total detections: {stats.get('object_detection', {}).get('total_detections', 0)}")
    
    if 'last_updated' in stats:
        print(f"   Last updated: {stats['last_updated']}")
    
    # List recent results
    print(f"\n📋 RECENT FACE DETECTION RESULTS:")
    face_results = Config.list_saved_results(detection_type="face", limit=5)
    if face_results:
        for result in face_results:
            print(f"   • {result['result_id']} - {result['total_detections']} faces ({result['timestamp']})")
    else:
        print("   No face detection results found")
    
    print(f"\n📋 RECENT OBJECT DETECTION RESULTS:")
    object_results = Config.list_saved_results(detection_type="object", limit=5)
    if object_results:
        for result in object_results:
            print(f"   • {result['result_id']} - {result['total_detections']} objects ({result['timestamp']})")
    else:
        print("   No object detection results found")
    
    # Show directory structure
    print(f"\n📁 RESULT DIRECTORY STRUCTURE:")
    print(f"   • Main results: {Config.RESULTS_DIR}")
    print(f"   • Face results: {Config.FACE_RESULTS_DIR}")
    print(f"   • Object results: {Config.OBJECT_RESULTS_DIR}")
    print(f"   • Annotated images: {Config.ANNOTATED_IMAGES_DIR}")
    print(f"   • Metadata: {Config.METADATA_DIR}")
    print(f"   • Statistics: {Config.STATISTICS_DIR}")

def main():
    """Main demonstration function"""
    print("🚀 COMPREHENSIVE RESULT SAVING SYSTEM DEMONSTRATION")
    print("This script demonstrates the enhanced result saving capabilities")
    print("of the Face Detection and Object Detection project.")
    
    # Create necessary directories
    Config.create_directories()
    print(f"\n✅ Created result directories in: {Config.RESULTS_DIR}")
    
    try:
        # Demonstrate face detection
        demonstrate_face_detection_results()
        
        # Demonstrate object detection
        demonstrate_object_detection_results()
        
        # Demonstrate statistics and management
        demonstrate_statistics_and_management()
        
        print("\n" + "=" * 60)
        print("✅ DEMONSTRATION COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nKey Features Demonstrated:")
        print("• Comprehensive metadata saving (JSON format)")
        print("• Annotated image generation with bounding boxes")
        print("• Detection-specific analysis and statistics")
        print("• Organized file structure with timestamps")
        print("• Performance metrics and processing information")
        print("• Result listing and management functions")
        
        print(f"\n📂 Check the results directory: {Config.RESULTS_DIR}")
        print("   All detection results, images, and metadata are saved there.")
        
    except Exception as e:
        print(f"\n❌ Error during demonstration: {e}")
        print("Make sure you have:")
        print("1. Installed all required dependencies (pip install -r requirements.txt)")
        print("2. Added sample images to data/sample_images/")
        print("3. Proper file permissions for creating directories")

if __name__ == "__main__":
    main()
