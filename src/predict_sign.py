import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

model = load_model("../sign_model.h5")
categories = sorted(os.listdir("../dataset/asl_alphabet_train"))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape
    x1, y1 = int(width/2 - 150), int(height/2 - 150)
    x2, y2 = int(width/2 + 150), int(height/2 + 150)

    roi = frame[y1:y2, x1:x2]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    # Prepare ROI for prediction
    img = cv2.resize(roi, (64,64))
    img = np.expand_dims(img, axis=0) / 255.0

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    label = categories[class_index]

    cv2.putText(frame, f"Prediction: {label}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Sign Language Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
