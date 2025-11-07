# Installation Guide

## System Requirements

- Python 3.8 or higher
- Windows 10/11 or macOS
- At least 4GB RAM (8GB recommended)
- 2GB free disk space

## Installation Steps

### 1. Download the Project
Extract the project files to your desired location on your computer.

### 2. Create Virtual Environment

**On Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**On macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Applications
The YOLO models will download automatically on first run.

**Face Detection:**
```bash
python app_face.py
```
Open http://localhost:5001 in your browser

**Object Detection:**
```bash
python app_object.py
```
Open http://localhost:5002 in your browser

## Troubleshooting

**"No module named 'cv2'"**
```bash
pip install opencv-python
```

**Python not found (Windows)**
- Install Python from python.org
- Make sure "Add to PATH" is checked during installation

**Permission denied (macOS)**
```bash
sudo pip install -r requirements.txt
```

That's it! The system will handle everything else automatically.
