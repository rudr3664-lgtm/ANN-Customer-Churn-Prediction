ANN Customer Churn Prediction

Project Overview

This project uses an Artificial Neural Network (ANN) to predict whether a bank customer is likely to leave the bank or stay.

The model learns patterns from customer information such as credit score, age, balance, geography, gender and other banking details.

Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- TensorFlow / Keras
- Scikit-learn

Dataset

Dataset: Bank Customer Churn Modelling

The dataset contains customer information with the following features:

- CreditScore
- Geography
- Gender
- Age
- Tenure
- Balance
- Num Of Products
- Has Credit Card
- Is Active Member
- Estimated Salary

Target Column: Churn

- 0 = Customer stays
- 1 = Customer leaves

CustomerId and Surname are removed during preprocessing.

ANN Architecture

The Artificial Neural Network consists of:

- Input Layer: 11 Features
- Hidden Layer 1: 64 Neurons (ReLU)
- Dropout: 0.2
- Hidden Layer 2: 32 Neurons (ReLU)
- Hidden Layer 3: 16 Neurons (ReLU)
- Output Layer: 1 Neuron (Sigmoid)

Model Configuration

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Evaluation Metric: Accuracy
- Epochs: 30
- Batch Size: 32

Project Workflow

1. Import Libraries
2. Load Dataset
3. Data Preprocessing
4. Categorical Encoding
5. Train-Test Split
6. Feature Scaling
7. ANN Model Building
8. Model Compilation
9. Model Training
10. Model Evaluation
11. Predictions
12. Confusion Matrix
13. Classification Report
14. Model Saving

Installation

Install the required libraries:

pip install numpy pandas matplotlib seaborn tensorflow scikit-learn

How to Run

1. Download or clone this repository.
2. Keep the CSV dataset in the project folder.
3. Run the Python file:

python ann_project.py

Project Files

- "ann_project.py" – Complete ANN implementation.
- "Churn_Modelling.csv" – Customer dataset.
- "README.md" – Project documentation.
- "ANN_Churn_Model.keras" – Saved trained model (generated after training).

Model Evaluation

The model is evaluated using:

- Accuracy
- Loss
- Confusion Matrix
- Precision
- Recall
- F1-Score

Training and validation accuracy are also visualized using Matplotlib.

Objective

The objective of this project is to understand and implement Artificial Neural Networks for a real-world binary classification problem using TensorFlow and Keras.