Iris Classifier (Decision Tree)
Overview

This project demonstrates an end-to-end Machine Learning workflow using a Decision Tree Classifier on the classic Iris dataset.

The workflow includes:

Data loading and preprocessing
Model training
Model evaluation
Accuracy reporting
Confusion matrix visualization
🚀 Features
CLI-based execution (train.py)
Configurable parameters:
--test-size
--random-state
Prints model accuracy in new notebook
Saves confusion matrix as an image

Setup Instructions
1. Clone Repository
git clone https://github.com/kirankmr093-netizen/iris-classifier.git
cd iris-classifier
2. Create Virtual Environment
python -m venv venv
venv\Scripts\activate   # Windows
3. Install Dependencies
pip install -r requirements.txt
Usage

Run the training pipeline using CLI:

python src/train.py --test-size 0.2 --random-state 42
Output
Console Output
Accuracy: 0.93
Generated Files
outputs/
└── confusion_matrix.png