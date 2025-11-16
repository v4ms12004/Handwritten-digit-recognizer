🧠 Digit Image Recognizer (MNIST)

A beginner-friendly AI project that uses a Convolutional Neural Network (CNN) to recognize handwritten digits (0–9) from the MNIST dataset.

This project is perfect for learning the basics of image classification, neural networks, and TensorFlow/Keras.

⭐ Features

Loads the MNIST dataset (70,000 digit images)

Preprocesses images (scaling + reshaping)

Builds a simple CNN using TensorFlow/Keras

Trains the model to recognize digits

Evaluates accuracy on test images

Displays sample predictions with the actual vs predicted digit

Saves the trained model as digit_cnn_model.h5

📂 Project Structure
digit-image-recognizer/
│
├── main.py               # Main AI script (training + evaluation)
├── requirements.txt      # Required Python packages
└── README.md             # Project documentation

📦 Requirements

Make sure you have Python 3.8+ installed.

Install dependencies with:

pip install -r requirements.txt


This installs:

TensorFlow (deep learning framework)

NumPy (numerical operations)

Matplotlib (image display)

▶️ How to Run the Project
1. Clone the repository
git clone https://github.com/<YOUR_USERNAME>/digit-image-recognizer.git
cd digit-image-recognizer

2. (Optional but recommended) Create a virtual environment
python -m venv .venv


Activate it:

Windows:

.venv\Scripts\activate


Mac/Linux:

source .venv/bin/activate

3. Install dependencies
pip install -r requirements.txt

4. Run the project
python main.py


You will see:

Dataset information

Model summary

Training logs

Test accuracy

Pop-up windows showing digit predictions

A saved model will be created:

digit_cnn_model.h5

🖼️ How It Works (Simple Explanation)

Dataset
MNIST contains 28×28 grayscale images of digits 0–9.

Preprocessing

Pixel values are scaled from 0–255 → 0–1

Images are reshaped to (28, 28, 1) for CNNs

Neural Network (CNN)
The model uses:

Conv2D layers → detect patterns like curves and edges

MaxPooling2D → reduce image size

Flatten → turn the image into a long vector

Dense layers → final classification

Softmax → output probabilities for digits 0–9

Training
The model learns by adjusting weights over 5 epochs.

Evaluation
Achieves around 97–99% accuracy on test images.

Prediction
The script shows sample images and the model’s predictions.

📈 Example Output
=== Evaluation on test data ===
Test accuracy: 0.9875
Test loss: 0.0451


Pop-up images display:

The digit image

True label

Predicted label

💾 Saving the Model

After training, the model is automatically saved:

digit_cnn_model.h5


You can later load it to make predictions without retraining.

🚀 Future Improvements

You can expand this project by:

Adding a script to upload your own handwritten digits

Building a web app using Flask or Streamlit

Visualizing CNN feature maps

Trying different CNN architectures

Adding data augmentation to improve accuracy

🧑‍💻 Author

Created by Vamsi, learning AI one project at a time 🚀
Feel free to fork, star ⭐ this repo, and build on top of it!