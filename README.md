# 🌱 Plant Disease Detection API

A deep learning-based REST API for detecting diseases in plants using image classification. This project uses a TensorFlow Lite quantized model to identify 38 different plant conditions across 14 plant species, including various diseases and healthy states.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Supported Plant Species and Diseases](#supported-plant-species-and-diseases)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project provides a lightweight, efficient API for plant disease detection. Built with Flask and TensorFlow Lite, it offers real-time predictions with high accuracy (97% model accuracy). The API accepts plant leaf images and returns the detected disease along with a confidence score.

Perfect for:
- 🚜 Agricultural applications
- 📱 Mobile app backends
- 🔬 Research and educational projects
- 🌾 Smart farming solutions

## ✨ Features

- **High Accuracy**: Uses a quantized TensorFlow Lite model with 97% accuracy
- **Lightweight**: Optimized TFLite model (~12MB) for efficient inference
- **Multi-Species Support**: Identifies diseases across 14 different plant species
- **RESTful API**: Simple POST endpoint for easy integration
- **CORS Enabled**: Ready for cross-origin requests from web applications
- **Real-time Predictions**: Fast inference with confidence scores
- **38 Disease Classifications**: Comprehensive coverage of common plant diseases

## 🛠️ Tech Stack

### Languages & Frameworks
- **Python 3.x**: Core programming language
- **Flask**: Lightweight web framework for the REST API
- **TensorFlow Lite**: Optimized machine learning inference

### Key Libraries
- **TensorFlow**: Deep learning framework
- **NumPy**: Numerical computing
- **Pillow (PIL)**: Image processing
- **Flask-CORS**: Cross-Origin Resource Sharing support

### Model
- **TensorFlow Lite Quantized Model**: Compressed model for efficient deployment
- **Input Size**: 128x128 pixels
- **Output**: 38 classes (various plant diseases and healthy states)

## 📦 Installation

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)
- Virtual environment (recommended)

### Step-by-Step Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Moztafaa/plant-diseases-model.git
   cd plant-diseases-model
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   # On Windows
   python -m venv venv
   venv\Scripts\activate

   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify the model file**
   Ensure `tflite_qaware_model_97.tflite` is present in the root directory.

## 🚀 Usage

### Starting the Server

Run the Flask application:

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Making Predictions

#### Using cURL

```bash
curl -X POST http://localhost:5000/predict \
  -F "file=@/path/to/your/plant_image.jpg"
```

#### Using Python (requests library)

```python
import requests

url = "http://localhost:5000/predict"
image_path = "path/to/your/plant_image.jpg"

with open(image_path, "rb") as image_file:
    files = {"file": image_file}
    response = requests.post(url, files=files)
    
print(response.json())
```

#### Response Format

```json
{
  "predicted_class": "Tomato___Late_blight",
  "confidence": "95.34%"
}
```

#### Error Response

```json
{
  "error": "No file provided"
}
```

### Using JavaScript (Fetch API)

```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);

fetch('http://localhost:5000/predict', {
  method: 'POST',
  body: formData
})
.then(response => response.json())
.then(data => {
  console.log('Predicted Class:', data.predicted_class);
  console.log('Confidence:', data.confidence);
})
.catch(error => console.error('Error:', error));
```

## 🔌 API Endpoints

### POST /predict

Analyzes an uploaded plant image and returns disease prediction.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: Form data with a file field named `file`

**Response:**
- Success (200):
  ```json
  {
    "predicted_class": "Disease_name",
    "confidence": "XX.XX%"
  }
  ```
- Error (400/500):
  ```json
  {
    "error": "Error message"
  }
  ```

## 🌿 Supported Plant Species and Diseases

The model can identify 38 different conditions across the following plants:

### Apple
- Apple Scab
- Black Rot
- Cedar Apple Rust
- Healthy

### Blueberry
- Healthy

### Cherry
- Powdery Mildew
- Healthy

### Corn (Maize)
- Cercospora Leaf Spot / Gray Leaf Spot
- Common Rust
- Northern Leaf Blight
- Healthy

### Grape
- Black Rot
- Esca (Black Measles)
- Leaf Blight (Isariopsis Leaf Spot)
- Healthy

### Orange
- Huanglongbing (Citrus Greening)

### Peach
- Bacterial Spot
- Healthy

### Pepper (Bell)
- Bacterial Spot
- Healthy

### Potato
- Early Blight
- Late Blight
- Healthy

### Raspberry
- Healthy

### Soybean
- Healthy

### Squash
- Powdery Mildew

### Strawberry
- Leaf Scorch
- Healthy

### Tomato
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites (Two-Spotted Spider Mite)
- Target Spot
- Tomato Yellow Leaf Curl Virus
- Tomato Mosaic Virus
- Healthy

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

### How to Contribute

1. **Fork the repository**
   Click the 'Fork' button at the top right of this page.

2. **Clone your fork**
   ```bash
   git clone https://github.com/your-username/plant-diseases-model.git
   cd plant-diseases-model
   ```

3. **Create a new branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

4. **Make your changes**
   - Add new features
   - Fix bugs
   - Improve documentation
   - Optimize performance

5. **Test your changes**
   Ensure the API still works correctly:
   ```bash
   python app.py
   ```

6. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: Brief description of your changes"
   ```

7. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

8. **Create a Pull Request**
   Go to the original repository and click 'New Pull Request'

### Contribution Guidelines

- Write clear, descriptive commit messages
- Follow Python PEP 8 style guidelines
- Add comments to complex code sections
- Update documentation for new features
- Test your changes thoroughly before submitting

### Reporting Issues

Found a bug or have a suggestion? Please open an issue with:
- Clear description of the problem
- Steps to reproduce (for bugs)
- Expected vs. actual behavior
- Screenshots (if applicable)

## 📄 License

This project is licensed under the **MIT License**.

### MIT License

```
MIT License

Copyright (c) 2024 Plant Disease Detection API

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 📞 Contact & Support

- **Repository**: [github.com/Moztafaa/plant-diseases-model](https://github.com/Moztafaa/plant-diseases-model)
- **Issues**: [Report a bug or request a feature](https://github.com/Moztafaa/plant-diseases-model/issues)

---

### 🌟 If you find this project useful, please consider giving it a star!

Made with ❤️ for agriculture and plant health
