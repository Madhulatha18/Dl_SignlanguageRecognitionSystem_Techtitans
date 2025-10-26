import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# === Step 1: Dataset path ===
data_dir = "../dataset/asl_alphabet_train"

# Check if dataset path exists
if not os.path.exists(data_dir):
    raise FileNotFoundError(f"❌ Dataset not found! Please check path: {data_dir}")

categories = sorted(os.listdir(data_dir))
print(f"📁 Found {len(categories)} categories: {categories[:5]}...")

data = []
labels = []

print("\n📦 Loading images (this may take a few minutes)...")

# === Step 2: Load and preprocess images ===
for idx, category in enumerate(categories):
    folder = os.path.join(data_dir, category)
    if not os.path.isdir(folder):
        continue  # skip any non-folder files

    for img_name in os.listdir(folder)[:300]:  # limit to 300 images per category
        img_path = os.path.join(folder, img_name)
        image = cv2.imread(img_path)

        if image is None:
            print(f"⚠️ Skipping unreadable image: {img_path}")
            continue

        image = cv2.resize(image, (64, 64))
        data.append(image)
        labels.append(idx)

print(f"✅ Loaded {len(data)} images successfully!")

# === Step 3: Convert to arrays and normalize ===
data = np.array(data, dtype="float32") / 255.0
labels = np.array(labels)
labels = to_categorical(labels, num_classes=len(categories))

# === Step 4: Train/test split ===
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print(f"📊 Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# === Step 5: Define CNN model ===
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(categories), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# === Step 6: Train the model ===
print("\n🚀 Starting training...")
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# === Step 7: Save model ===
save_path = "../sign_model.h5"
model.save(save_path)
print(f"\n🎉 Training complete! Model saved as: {save_path}")
