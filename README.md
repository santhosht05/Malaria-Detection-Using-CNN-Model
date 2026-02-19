🦠 Malaria Detection Using CNN Model

A Deep Learning–based web application that detects Malaria-infected red blood cells from microscopic blood smear images using a Convolutional Neural Network (CNN).

This project leverages Computer Vision and Deep Learning to assist in automated malaria diagnosis, reducing manual errors and improving screening efficiency.

📌 Project Overview

Malaria is a life-threatening disease caused by parasites transmitted through mosquito bites. Traditional diagnosis involves manual inspection of blood smear images, which is:

Time-consuming

Error-prone

Requires trained professionals

This project automates the detection process using a CNN model trained on cell images to classify them as:

✅ Parasitized (Infected)

❌ Uninfected (Healthy)

🚀 Features

🧠 Deep Learning based image classification

📷 Image upload functionality

📊 Binary classification (Parasitized / Uninfected)

📈 Model accuracy evaluation

🖥️ Simple and user-friendly interface

⚡ Fast prediction results

🛠️ Tech Stack
💻 Programming Language

Python

📚 Libraries Used

TensorFlow / Keras

NumPy

Matplotlib

OpenCV

Flask (if web app is included)

🧠 Deep Learning

Convolutional Neural Network (CNN)

Image preprocessing

Model training & validation

📂 Project Structure
Malaria-Detection-Using-CNN-Model/
│
├── dataset/
│   ├── Parasitized/
│   └── Uninfected/
│
├── model/
│   └── malaria_cnn_model.h5
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md

🧠 Model Architecture

The CNN model includes:

Convolution Layers

ReLU Activation

MaxPooling Layers

Flatten Layer

Dense Layers

Sigmoid Output Layer (Binary Classification)

Input:

Cell Image (Resized)

Output:

Probability of Infection

📊 Dataset

The dataset consists of microscopic images of red blood cells categorized into:

Parasitized

Uninfected

Images are preprocessed using:

Resizing

Normalization

Augmentation (if applied)

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/santhosht05/Malaria-Detection-Using-CNN-Model.git
cd Malaria-Detection-Using-CNN-Model

2️⃣ Create Virtual Environment (Recommended)
python -m venv venv
venv\Scripts\activate   # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

▶️ Run the Project
If Training Model:
python train_model.py

If Running Web App:
python app.py


Then open:

http://127.0.0.1:5000/
