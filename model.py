import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np

train_dir = r"C:\Users\Subha\OneDrive\Desktop\cats_vs_dogs\train"
test_dir = r"C:\Users\Subha\OneDrive\Desktop\cats_vs_dogs\test"
             

 # Data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1/255.,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

# # Only rescale for validation
val_datagen = ImageDataGenerator(
    rescale=1/255.,
    validation_split=0.2
)

# # Training data
train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

# # Validation data
val_data = val_datagen.flow_from_directory(
    train_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# # Load MobileNetV2 pretrained model (without top layers)
base_model = MobileNetV2(input_shape=(150,150,3),
                         include_top=False,
                         weights='imagenet')
base_model.trainable = False  # freeze base model

# # Build the model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# # Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# # Early stopping callback
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# # Train the model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,  # can train more because EarlyStopping is used
    callbacks=[early_stop]
)

# # Evaluate on test data
test_datagen = ImageDataGenerator(rescale=1/255.)
test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(150,150),
    batch_size=32,
    class_mode='binary',
    shuffle = False
)   

test_loss, test_acc = model.evaluate(test_data)
print(f"Test Accuracy: {test_acc*100:.2f}%")


# Predict on test dataset
test_data.reset()
predictions = model.predict(test_data , verbose = 0)
predicted_classes = (predictions > 0.5).astype(int).flatten()

# True labels
true_classes = test_data.classes
class_labels = list(test_data.class_indices.keys())

# Count cats and dogs
total_cats = sum(true_classes == 0)
total_dogs = sum(true_classes == 1)

# Compare predictions
correct = np.sum(predicted_classes == true_classes)
wrong = len(true_classes) - correct
accuracy = (correct / len(true_classes)) * 100

# Final results
print("===== TEST RESULTS =====")
print(f"Total Cats: {total_cats}")
print(f"Total Dogs: {total_dogs}")
print(f"Correct Predictions: {correct}")
print(f"Wrong Predictions: {wrong}")
print(f"Accuracy: {accuracy:.2f}%")
print("========================")



test_loss, test_acc = model.evaluate(test_data)
print(f"Test Accuracy: {test_acc*100:.2f}%")

#save the model

model.save("cats_vs_dogs_cnn_model.h5")
print("Model saved successfully!")

#loss and accuracy

import matplotlib.pyplot as plt

# Plot training & validation accuracy
plt.figure(figsize=(6,4))
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'])
plt.show()

# Plot training & validation loss
plt.figure(figsize=(6,4))
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'])
plt.show()


#predictions
import pandas as pd

results = pd.DataFrame({
    "Filename": test_data.filenames,
    "Actual": [class_labels[i] for i in true_classes],
    "Predicted": [class_labels[i] for i in predicted_classes]
})

results.to_csv("prediction_results.csv", index=False)
print("Results saved to prediction_results.csv")

# Save training history (accuracy, val_accuracy, loss, val_loss) to CSV

history_data = pd.DataFrame({
    "epoch": range(1, len(history.history['accuracy']) + 1),
    "accuracy": history.history['accuracy'],
    "val_accuracy": history.history['val_accuracy'],
    "loss": history.history['loss'],
    "val_loss": history.history['val_loss']
})

history_data.to_csv("training_history.csv", index=False)
print("Training history saved to training_history.csv")