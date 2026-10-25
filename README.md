# AI-Based Sign Language Converter

A real-time American Sign Language (ASL) alphabet recognition system. A CNN built with TensorFlow/Keras is trained on the ASL Alphabet dataset, and OpenCV uses the webcam to predict the hand gesture and show the letter on screen.

## Features

- Real-time gesture prediction using a webcam
- CNN trained on the ASL Alphabet dataset (Kaggle)
- Accuracy ~95% (validation accuracy, see the training output)
- Offline prediction: no internet needed once the model is trained

## Tech Stack

- Python 3.10 or 3.11
- TensorFlow / Keras (CNN model)
- OpenCV (webcam and image processing)
- NumPy
- scikit-learn (train/test split)

## Project Structure

```
Dl_SignlanguageRecognitionSystem_Techtitans/
├── dataset/
│   └── asl_alphabet_train/
│       ├── A/
│       ├── B/
│       └── ... (one folder per class)
├── src/
│   ├── train_model.py      # trains the CNN and saves sign_model.h5
│   └── predict_sign.py     # real-time webcam prediction
├── sign_model.h5           # created after training
├── requirements.txt
└── README.md
```

## Dataset

Download the ASL Alphabet dataset from Kaggle (a free Kaggle account is needed):
https://www.kaggle.com/datasets/grassknoted/asl-alphabet

Unzip it so that the class folders (A, B, C, ... ) are directly inside `dataset/asl_alphabet_train/`.
Note: the zip may contain a nested `asl_alphabet_train/asl_alphabet_train/` folder. Move the inner folder so the path is exactly `dataset/asl_alphabet_train/A/...`.

## How to Run

1. Clone the repository
   ```
   git clone https://github.com/Madhulatha18/Dl_SignlanguageRecognitionSystem_Techtitans.git
   cd Dl_SignlanguageRecognitionSystem_Techtitans
   ```
2. Create and activate a virtual environment
   ```
   python -m venv .venv
   .\.venv\Scripts\activate        # Windows
   source .venv/bin/activate       # macOS / Linux
   ```
3. Install the dependencies
   ```
   pip install -r requirements.txt
   ```
4. Add the dataset as described in the Dataset section above.
5. Train the model (run from inside the `src` folder; takes a few minutes)
   ```
   cd src
   python train_model.py
   ```
   This creates `sign_model.h5` in the project root.
6. Run the real-time prediction (also from inside `src`)
   ```
   python predict_sign.py
   ```
   Show your hand inside the green box. The predicted letter appears at the top left. Press `q` to quit.

## How It Works

1. `train_model.py` loads up to 300 images per class, resizes them to 64x64, normalizes pixel values to 0-1, and splits the data 80% training and 20% testing.
2. A CNN (2 convolution + max-pooling blocks, a dense layer with dropout, and a softmax output) is trained for 10 epochs with the Adam optimizer and categorical crossentropy loss, then saved as `sign_model.h5`.
3. `predict_sign.py` loads the saved model, reads webcam frames with OpenCV, crops the green box area, applies the same resize and normalization, and shows the class with the highest probability.

## Notes

- Always run both scripts from inside the `src` folder, because the paths in the scripts are relative (`../dataset`, `../sign_model.h5`).
- Works best with good lighting and a plain background.

