# Object Detection Web Application
# Flask web app for general object detection with 80 COCO classes

import os
import time
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import cv2
from src.object_core import ObjectDetectionEngine
from pathlib import Path

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Initialize object detection engine
object_engine = ObjectDetectionEngine()

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main page"""
    return render_template('object_index.html')

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'object_detection'
    })

@app.route('/detect', methods=['POST'])
def detect_objects():
    """Object detection endpoint"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, GIF, BMP, WEBP'}), 400
        
        # Save uploaded file
        timestamp = int(time.time())
        filename = secure_filename(file.filename)
        unique_filename = f"{timestamp}_{filename}"
        file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        file.save(file_path)
        
        # Use preset confidence threshold
        confidence_threshold = 0.4
        
        # Perform object detection with comprehensive result saving
        detection_result = object_engine.detect_objects(file_path, confidence_threshold, save_results=True)
        
        # Extract results
        results = detection_result['detection_results']
        saved_files = detection_result['saved_files']
        detected_objects = results['objects']
        
        # Group objects by category
        categories = {}
        for obj in detected_objects:
            category = obj['category']
            if category not in categories:
                categories[category] = []
            categories[category].append(obj)
        
        # Get annotated image path
        annotated_image_path = saved_files.get("annotated_image", "")
        result_image_url = None
        if annotated_image_path and os.path.exists(annotated_image_path):
            result_image_url = f'/results/annotated_images/{Path(annotated_image_path).name}'
        
        # Prepare response with JSON serializable data
        response = {
            'success': True,
            'objects_detected': int(results['total_objects']),
            'processing_time': float(results['processing_time']),
            'original_image': f'/uploads/{unique_filename}',
            'result_image': result_image_url,
            'objects': [],
            'categories': categories
        }
        
        # Add object details with JSON serializable data
        for obj in detected_objects:
            x1, y1, x2, y2 = obj['bbox']
            response['objects'].append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': float(obj['confidence']),
                'class_name': str(obj['class_name']),
                'class_id': int(obj['class_id']),
                'width': int(x2 - x1),
                'height': int(y2 - y1)
            })
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'error': f'Detection failed: {str(e)}',
            'success': False
        }), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/results/<path:filename>')
def result_file(filename):
    """Serve result files from subdirectories"""
    return send_from_directory(RESULTS_FOLDER, filename)

@app.route('/stats')
def get_stats():
    """Get detection statistics"""
    try:
        upload_count = len([f for f in os.listdir(UPLOAD_FOLDER) if os.path.isfile(os.path.join(UPLOAD_FOLDER, f))])
        result_count = len([f for f in os.listdir(RESULTS_FOLDER) if os.path.isfile(os.path.join(RESULTS_FOLDER, f))])
        
        return jsonify({
            'total_uploads': upload_count,
            'total_results': result_count,
            'service': 'Object Detection',
            'classes_supported': 80,
            'categories': ['people', 'animals', 'vehicles', 'food', 'furniture', 'electronics', 'objects'],
            'uptime': 'Active'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Object Detection Web Application...")
    print("Access the app at: http://localhost:5002")
    print("API endpoints:")
    print("  POST /detect - Upload image for object detection")
    print("  GET /health - Health check")
    print("  GET /stats - Detection statistics")
    
    app.run(debug=True, host='0.0.0.0', port=5002)
