# 🖊️ Handwritten Digit Recognizer (scikit-learn)

This project trains a simple neural network on the built-in scikit-learn digits dataset (8×8 grayscale images of handwritten digits). It walks through loading the data, training, evaluation, and sample predictions with visualizations.

## ⭐ Features

- Loads and scales the scikit-learn digits dataset
- Trains a Multi-Layer Perceptron (MLP) classifier
- Live training-loss visualizer to monitor progress during fitting
- Prints evaluation metrics (accuracy + classification report)
- Displays sample predictions with their true/predicted labels

## 📂 Project Structure

```
Handwritten-digit-recognizer/
├── main.py           # End-to-end training + visualization script
├── requirements.txt  # Python dependencies
└── README.md         # Project overview and usage
```

## 📦 Requirements

Install dependencies with:

```
pip install -r requirements.txt
```

## ▶️ How to Run

From the project root:

```
python main.py
```

The script will:

1. Load and preprocess the digits dataset.
2. Train the MLP model while showing a live loss plot.
3. Print evaluation metrics on the test set.
4. Display a few test images with predicted labels.

> **Note:** The script opens matplotlib windows for the training-loss plot and sample predictions. If you're running in a headless environment, set an appropriate backend (e.g., `MPLBACKEND=Agg`) or skip the plots.
