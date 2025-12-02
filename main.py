"""
Handwritten Digit Recognizer (scikit-learn version)

This script:
1. Loads the digits dataset (images of handwritten digits 0-9)
2. Flattens and scales the images
3. Trains a simple neural network (MLPClassifier)
4. Evaluates accuracy on test data
5. Shows a few example images with predicted labels
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report


def load_and_preprocess_data():
    """
    Load the digits dataset and prepare it for training.
    """
    digits = load_digits()

    # images: (n_samples, 8, 8)
    # data:   (n_samples, 64) -> flattened 8x8 images
    X = digits.data          # features (flattened images)
    y = digits.target        # labels (0–9)

    print("=== Dataset Info ===")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Image size: 8x8 pixels")
    print(f"Data shape (samples, features): {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Target classes: {np.unique(y)}")
    print()

    # Scale features to [0, 1] range (originally 0–16)
    X = X / 16.0

    # Train-test split: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("=== Train/Test Split ===")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print()

    return X_train, X_test, y_train, y_test, digits


def build_and_train_model(X_train, y_train):
    """
    Build and train a simple neural network classifier.
    """
    # Configure the model for incremental training so we can visualize progress
    model = MLPClassifier(
        hidden_layer_sizes=(64,),  # one hidden layer with 64 neurons
        activation="relu",
        solver="adam",
        max_iter=1,  # one iteration per partial_fit call
        warm_start=True,
        random_state=42,
    )

    classes = np.unique(y_train)
    losses = []

    print("=== Training Model ===")

    plt.ion()
    fig, ax = plt.subplots()
    (line,) = ax.plot([], [], marker="o", label="Training loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training progress")
    ax.legend()

    epochs = 20
    for epoch in range(epochs):
        model.partial_fit(X_train, y_train, classes=classes)
        losses.append(model.loss_)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {model.loss_:.4f}")

        line.set_data(range(1, len(losses) + 1), losses)
        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.1)

    plt.ioff()
    plt.show()
    print("Training done!\n")

    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model and print accuracy and classification report.
    """
    print("=== Evaluating Model ===")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test data: {acc:.4f}")
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred))


def show_sample_predictions(model, X_test, y_test, digits, num_samples=5):
    """
    Show a few test images with their true and predicted labels.
    """
    print("\n=== Sample Predictions ===")
    # Choose random indices from the test set
    indices = np.random.choice(len(X_test), size=num_samples, replace=False)

    for i, idx in enumerate(indices):
        img_flat = X_test[idx]          # flattened 64-length vector
        img = img_flat.reshape(8, 8)    # back to 8x8 image for plotting
        true_label = y_test[idx]

        predicted_label = model.predict([img_flat])[0]

        print(f"Sample {i+1}: True label = {true_label}, Predicted = {predicted_label}")

        plt.imshow(img, cmap="gray")
        plt.title(f"True: {true_label}, Predicted: {predicted_label}")
        plt.axis("off")
        plt.show()


def main():
    # 1. Load and preprocess the data
    X_train, X_test, y_train, y_test, digits = load_and_preprocess_data()

    # 2. Build and train the model
    model = build_and_train_model(X_train, y_train)

    # 3. Evaluate the model
    evaluate_model(model, X_test, y_test)

    # 4. Show some predictions
    show_sample_predictions(model, X_test, y_test, digits, num_samples=5)


if __name__ == "__main__":
    main()
