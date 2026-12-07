
# Bone Fracture Detection System

## Project Overview

An AI-based bone fracture detection system using Faster R-CNN with ResNet50 and Feature Pyramid Network.

The model is trained using the FracAtlas dataset and identifies potential fracture regions in X-ray images.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- Pillow
- Faster R-CNN
- ResNet50 + FPN
- FracAtlas Dataset

## Project Structure

Bone_frac_detection/
│
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    └── best_fracture_model.pth

## Installation Instructions

1. Install Python 3.12.
2. Extract the project ZIP file.
3. Open the extracted folder in VS Code.
4. Open the terminal.
5. Install the required packages:

pip install -r requirements.txt

## Run the Application

Execute:

streamlit run app.py

The application will open in the browser at:

http://localhost:8501

## Usage

1. Upload a bone X-ray image.
2. Select the detection confidence threshold.
3. Click Run Fracture Analysis.
4. View the detected regions and model scores.

## Model Information

Architecture: Faster R-CNN
Backbone: ResNet50 + FPN
Dataset: FracAtlas
Classes: Background and Fractured

## Disclaimer

This project is developed for academic and research purposes only. It is not intended for clinical diagnosis.
