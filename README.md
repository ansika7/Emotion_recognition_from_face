# 🎭 Facial Emotion Recognition using 1D CNN (Face Landmarks)

This project implements a **Facial Emotion Recognition model** using facial landmark coordinates and a 1D Convolutional Neural Network (Conv1D).

Instead of raw images, the model uses extracted **83 facial landmark points (x, y, z coordinates)** for classification.

---

## 📌 Project Overview

- Input: Facial landmarks (83 × 3)
- Model: 1D Convolutional Neural Network
- Output: Emotion classification (6 classes)
- Framework: TensorFlow / Keras
- Evaluation: Accuracy, Confusion Matrix, Precision, Recall, F1-score

---

## 📂 Dataset

Two NumPy files are used:

- `data_mp.npy` → Landmark data
- `label (1).npy` → Emotion labels

```python
labels = np.load(path1)
landmarks = np.load(path2)
```

### Input Shape

```
(83, 3)
```

Each sample contains:
- 83 landmark points
- Each point has (x, y, z) coordinates

---

## 🧹 Data Preprocessing

### Label Cleaning

- "neutral" → replaced with "calm"
- "suprised" → corrected to "fearful"

### Label Encoding

```python
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)
labels_onehot = to_categorical(labels_encoded)
```

### Train-Test Split

```python
train_test_split(
    X, labels_onehot,
    test_size=0.2,
    stratify=labels_encoded,
    shuffle=True,
    random_state=42
)
```

Stratification ensures class balance.

---

## 🧠 Model Architecture

```python
inputs = tf.keras.Input(shape=(83,3))

x = Conv1D(64, 3, activation='relu', padding='same')(inputs)
x = BatchNormalization()(x)
x = Conv1D(64, 3, activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPooling1D()(x)

x = Conv1D(128, 3, activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = Conv1D(128, 3, activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPooling1D()(x)

x = GlobalAveragePooling1D()(x)

x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)

x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)

outputs = Dense(6, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)
```

---

## ⚙️ Model Compilation

```python
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

---

## 🚀 Model Training

```python
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32,
    verbose=1
)
```

---

## 🧪 Model Evaluation

```python
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test accuracy: {test_acc:.4f}")
```

---

## 📊 Performance Analysis

### Accuracy & Loss Curves

Training and validation metrics are plotted to analyze:

- Convergence
- Overfitting
- Underfitting

---

### 🔹 Confusion Matrix

```python
confusion_matrix(normalize='true')
```

Normalized confusion matrix shows per-class prediction accuracy.

---

### 🔹 Precision, Recall, F1-Score

Macro, Micro, and Weighted metrics are calculated:

```python
precision_score(...)
recall_score(...)
f1_score(...)
```

Per-class metrics are displayed using:

```python
precision_recall_fscore_support(...)
```

---

## 💾 Model Saving

```python
model.save("face_landmark_classifier.keras")
np.save("label_classes.npy", label_encoder.classes_)
```

Saved files:
- Trained model
- Label encoder classes

---

## 📈 Key Features

✔ Uses landmark-based representation instead of images  
✔ Conv1D architecture for sequence-like landmark data  
✔ Batch Normalization for stable training  
✔ Dropout for regularization  
✔ Stratified data split  
✔ Detailed performance metrics  

---

## 🔮 Future Improvements

- Use Attention mechanism on landmarks
- Try Temporal modeling (if video-based data)
- Hyperparameter tuning
- Add class imbalance handling
- Convert to real-time inference system


