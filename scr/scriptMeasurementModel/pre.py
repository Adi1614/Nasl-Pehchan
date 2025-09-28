import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import StandardScaler, LabelEncoder
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout
import tensorflow as tf

# -------------------------------
# Step 1: Load dataset
# -------------------------------
df = pd.read_csv('CattleDat.csv')

# Features (X) and labels (y)
X = df.drop(columns=["Breed"]).values
y = df["Breed"].values

# -------------------------------
# Step 2: Preprocessing
# -------------------------------
# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Save preprocessing info for mobile
preprocessing = {
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "classes": le.classes_.tolist()
}
with open("preprocessing.json", "w") as f:
    json.dump(preprocessing, f)

print(" Preprocessing parameters saved to preprocessing.json")

# -------------------------------
# Step 3: Define Model
# -------------------------------
NUM_FEATURES = X_scaled.shape[1]   # should be 10
NUM_CLASSES = y_categorical.shape[1]

model = Sequential([
    Dense(64, activation='relu', input_shape=(NUM_FEATURES,)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------------------
# Step 4: Train
# -------------------------------
history = model.fit(
    X_scaled, y_categorical,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    verbose=1
)

# -------------------------------
# Step 5: Save Keras Model
# -------------------------------
model.save("breed_measurements_model.h5")
print(" Keras model saved as breed_measurements_model.h5")

# -------------------------------
# Step 6: Convert to TensorFlow Lite
# -------------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("breed_measurements_model.tflite", "wb") as f:
    f.write(tflite_model)

print(" TFLite model saved as breed_measurements_model.tflite")
