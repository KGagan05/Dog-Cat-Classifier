🐱🐶 Cat vs Dog Image Classifier

Overview

This project builds a Convolutional Neural Network (CNN) using PyTorch to classify images of cats and dogs. The model learns visual features from images and predicts whether the image contains a cat or a dog.

Dataset

The project uses the Dogs vs Cats dataset.

Classes:
	•	Cat
	•	Dog

Dataset structure:

data/
 ├── train/
 │   ├── cat/
 │   └── dog/
 └── test/
     ├── cat/
     └── dog/

Technologies Used
	•	Python
	•	PyTorch
	•	Torchvision
	•	NumPy

Model Architecture

The CNN model includes:
	•	Convolution Layer
	•	ReLU Activation
	•	Max Pooling
	•	Fully Connected Layer
	•	Output Layer (2 classes)

Pipeline:
Image → CNN → Prediction (Cat / Dog)

How to Run

Install dependencies:
pip install torch torchvision numpy matplotlib

Run the training script:
python train.py