# 🦴 AI-Based Bone Fracture Detection Using Deep Learning

## 📌 Project Overview

Bone fractures are among the most common musculoskeletal injuries and require accurate and timely diagnosis. Traditional fracture identification involves examining X-ray images manually, which can be time-consuming and may require significant expertise.

**AI-Based Bone Fracture Detection** is a deep learning-powered computer vision application designed to assist in identifying bone fractures from X-ray images.

The system uses **Faster R-CNN with a ResNet50 backbone and Feature Pyramid Network (FPN)** to analyze X-ray images and identify potential fracture regions.

The application provides an interactive interface through Streamlit, allowing users to upload X-ray images and visualize the model's detection results.

The primary objective is to explore how Artificial Intelligence and Deep Learning can support medical image analysis and assist healthcare professionals.

## 🎯 Project Objectives

- Develop an intelligent system for detecting bone fractures from X-ray images.
- Apply deep learning techniques to medical image analysis.
- Implement an object detection model using Faster R-CNN.
- Utilize ResNet50 with Feature Pyramid Network for feature extraction.
- Identify potential fracture regions using bounding boxes.
- Develop an interactive web interface for image upload and prediction.
- Explore the application of computer vision in healthcare.

## ✨ Key Features

- **Automated Fracture Detection:** Analyze uploaded X-ray images using a trained deep learning model.
- **Object Detection:** Identify suspected fracture regions using bounding boxes.
- **Deep Learning Architecture:** Utilize Faster R-CNN with ResNet50 and FPN.
- **Interactive Interface:** Upload and analyze images through a Streamlit application.
- **Trained Model Integration:** Load the saved PyTorch model checkpoint for inference.
- **Visual Results:** Display detection results directly through the application.
- **Medical Image Analysis:** Apply computer vision techniques to bone X-ray images.

## 🧠 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision |
| Object Detection | Faster R-CNN |
| Feature Extraction | ResNet50 |
| Feature Pyramid | FPN |
| Dataset | FracAtlas |
| Frontend / Interface | Streamlit |
| Image Processing | PIL, OpenCV |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git and GitHub |
| Large File Management | Git LFS |

## 🏗️ Model Architecture

The project utilizes **Faster R-CNN (Region-Based Convolutional Neural Network)**, a two-stage object detection architecture.

### 1. Faster R-CNN

Faster R-CNN is an object detection framework that identifies objects and predicts their locations within an image.

It consists of two major components:

- Region Proposal Network (RPN)
- Detection Network

The model generates region proposals and performs classification and bounding-box regression to identify suspected fracture regions.

### 2. ResNet50 Backbone

ResNet50 is used as the feature extraction backbone.

It extracts important visual patterns from X-ray images, including:

- Bone structures
- Edges and boundaries
- Texture variations
- Structural abnormalities

Residual connections help the network learn deeper feature representations.

### 3. Feature Pyramid Network (FPN)

FPN enhances feature extraction by combining information from multiple feature-map levels.

This helps the object detection system analyze fracture regions at different scales.

### 4. Bounding Box Detection

The trained model predicts bounding boxes around detected fracture regions.

These bounding boxes help visualize the approximate location of suspected abnormalities in the X-ray image.

## 🔄 System Workflow

1. The user uploads a bone X-ray image.
2. The application loads and preprocesses the image.
3. The processed image is passed to the trained Faster R-CNN model.
4. The model extracts relevant image features.
5. The Region Proposal Network identifies candidate regions.
6. The detection network predicts fracture locations and bounding boxes.
7. The application processes the model predictions.
8. The detection results are displayed through the Streamlit interface.

## 📂 Dataset

### FracAtlas Dataset

This project utilizes the **FracAtlas dataset**, a publicly available dataset designed for bone fracture detection and analysis using X-ray images.

The dataset provides medical imaging data that can be used for developing and evaluating computer vision models for fracture identification.

Dataset source:

https://github.com/wy-boris/FracAtlas

### Dataset Applications

- Training deep learning models.
- Learning bone image characteristics.
- Identifying fracture-related patterns.
- Supporting object detection experiments.
- Evaluating fracture detection performance.

## 🛠️ Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

Make sure the following are installed:

- Python 3.x
- Git
- Git LFS
- pip
- VS Code (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Devisri-Suresh/Fracture_Detection.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Fracture_Detection
```

### Step 3: Download Git LFS Files

The trained model is stored using Git Large File Storage (LFS).

Run:

```bash
git lfs install
git lfs pull
```

### Step 4: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📁 Project Structure

```text
Fracture_Detection/
│
├── models/
│   └── best_fracture_model.pth
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitattributes
```

### File Descriptions

| File / Directory | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `models/` | Directory containing the trained model |
| `best_fracture_model.pth` | Saved PyTorch model checkpoint |
| `requirements.txt` | Python dependency list |
| `README.md` | Project documentation |
| `.gitattributes` | Git LFS tracking configuration |

## 📊 Expected Application Output

The application allows users to upload an X-ray image and view the model's detection output.

The output visualization may include:

- Uploaded X-ray image.
- Predicted fracture regions.
- Bounding boxes around detected regions.
- Model confidence scores, where provided by the application.

## 🚀 Future Enhancements

The project can be further enhanced through:

- Integration of additional bone X-ray datasets.
- Improved model performance through hyperparameter tuning.
- Enhanced detection of small and complex fractures.
- Model explainability using Grad-CAM and other visualization techniques.
- Deployment through cloud-based platforms.
- Development of a dedicated healthcare-oriented dashboard.
- Support for additional medical imaging formats.
- Integration of real-time inference capabilities.

## ⚠️ Limitations and Medical Disclaimer

This project is developed for educational, research, and experimental purposes.

The model's predictions should not be considered a definitive medical diagnosis.

It is intended as an AI-assisted research prototype and is not a replacement for professional medical evaluation, radiologists, or qualified healthcare professionals.

Clinical validation is required before any real-world medical use.

## 👩‍💻 Developer

**Devisri Suresh**

- GitHub: https://github.com/Devisri-Suresh
- Project Repository: https://github.com/Devisri-Suresh/Fracture_Detection

## ⭐ Support

If you find this project interesting or useful, consider giving the repository a ⭐ on GitHub!

Your support is appreciated.


  © 2026 Devisri Suresh. All Rights Reserved.
</p>
