# ✏️ Handwritten Digit Recognizer

A Streamlit web app that recognizes handwritten digits (0-9) using an Artificial Neural Network (ANN) trained on the MNIST dataset.

**🚀 Live demo:** [Open the app](https://handwritten-digit-recognizer-ann-szdwnhkebfgbfbvjjirobz.streamlit.app/)

## Features

- Draw a digit on the canvas, or upload a PNG/JPG image
- See the predicted digit and the model's confidence
- View the probability for all 10 digits
- Preview the 28×28 image the model actually receives

## How the model was trained

The full training code is in [`MNIST_Deeplearing.ipynb`](MNIST_Deeplearing.ipynb), written in Google Colab.

1. **Load the data:** MNIST from `keras.datasets`, with 60,000 training and 10,000 test images of 28×28 grayscale digits.
2. **Explore the data:** checked the array shapes, labels and pixel range (0-255), and plotted sample digits.
3. **Scale the pixels:** divided by 255 to bring values into the range 0-1.
4. **Build the network:**

   | Layer | Output | Parameters |
   |---|---|---|
   | Flatten | 784 values | 0 |
   | Dense, ReLU | 140 neurons | 109,900 |
   | Dense, Softmax | 10 neurons | 1,410 |
   | **Total** | | **111,310** |

5. **Compile:** Adam optimizer, sparse categorical cross-entropy loss, accuracy metric.
6. **Train:** 50 epochs with batch size 50. 20% of the training data was held out for validation (48,000 training, 12,000 validation).
7. **Evaluate:** predicted the test set, took the class with the highest probability and measured it with scikit-learn's `accuracy_score`.
8. **Diagnose:** plotted training and validation accuracy and loss.
9. **Save:** exported the model as `mnist_model.keras` for the app.

## Results

| Metric | Value |
|---|---|
| Test accuracy | 98.01% |
| Final training accuracy | 99.97% |
| Final validation accuracy | 97.87% |

Validation loss was lowest around epoch 6 (0.086) and rose to 0.149 by epoch 50, while training accuracy kept climbing. This shows the model overfits, and early stopping is a possible improvement.

## How the app works

1. The trained model is loaded once and cached.
2. The drawn or uploaded image is converted to grayscale, with a white digit on a black background.
3. The digit is cropped, resized to fit a 20×20 box and centred by centre of mass on a 28×28 image, matching the MNIST format.
4. Pixels are scaled to 0-1.
5. The model returns a probability for each digit, and the highest one is the prediction.

## Tech stack

| Purpose | Technology |
|---|---|
| Language | Python 3.13 |
| Deep learning | TensorFlow, Keras |
| Web app | Streamlit |
| Drawing canvas | streamlit-drawable-canvas |
| Image processing | NumPy, Pillow |
| Training and evaluation | Google Colab, Matplotlib, scikit-learn |
| Deployment | Streamlit Community Cloud |

## Project structure

```
├── app.py                    # Streamlit application
├── MNIST_Deeplearing.ipynb   # Model training notebook
├── mnist_model.keras         # Trained model
├── requirements.txt          # Dependencies
└── README.md
```

## Run locally

Requires Python 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Recognizes one digit at a time.
- Real handwriting and photos may be less accurate than the MNIST test score, especially with shadows or cluttered backgrounds.
