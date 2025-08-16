import tensorflow as tf
import numpy as np
from PIL import Image
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Define the invasive plant species we want to identify
plant_species = ['Japanese Knotweed', 'Garlic Mustard', 'Buckthorn']
num_classes = len(plant_species)

# Create a synthetic dataset
def create_synthetic_dataset(num_samples_per_class=50):
    """Creates a synthetic dataset of invasive plant images."""
    images = []
    labels = []
    for i, species in enumerate(plant_species):
        for _ in range(num_samples_per_class):
            # Generate a random image (replace with more realistic image generation if needed)
            img = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(img)
            images.append(img)
            labels.append(i)  # Assign label based on species index
    return images, labels

# Create the dataset
images, labels = create_synthetic_dataset()

# Convert images to numpy arrays and normalize
image_size = (64, 64)
X = np.array([np.array(img.resize(image_size)) for img in images])
X = X / 255.0  # Normalize pixel values to be between 0 and 1
y = np.array(labels)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')  # Output layer with softmax
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',  # Use sparse categorical crossentropy for integer labels
              metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")

# Make predictions (example)
predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)

# Print some predictions
print("Sample Predictions:")
for i in range(5):
    print(f"Image {i+1}: Predicted - {plant_species[predicted_labels[i]]}, Actual - {plant_species[y_test[i]]}")

# Visualize some predictions
def visualize_predictions(images, true_labels, predicted_labels, class_names, num_images=5):
    """Visualizes a few predictions from the model."""
    plt.figure(figsize=(12, 6))
    for i in range(num_images):
        plt.subplot(1, num_images, i + 1)
        plt.imshow(images[i])
        plt.title(f"True: {class_names[true_labels[i]]}\nPredicted: {class_names[predicted_labels[i]]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

visualize_predictions(X_test[:5], y_test[:5], predicted_labels[:5], plant_species)