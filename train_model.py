import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Rescaling
import numpy as np
import pickle

IMAGE_SIZE = 256
BATCH_SIZE = 32
CHANNELS = 3
EPOCHS = 10  
DATASET_PATH = 'dataset'  # Path to your 'dataset' folder

def main():
    """
    Main function to load data, build, train, and save the model.
    """
    print("Loading and preprocessing data...")

    # Load dataset from directory
    train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE
    )

    validation_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE
    )

    class_names = train_dataset.class_names
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    # --- Build the CNN Model ---
    print("Building the model...")
    model = Sequential([
        Rescaling(1.0 / 255, input_shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)),

        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    # --- Compile the Model ---
    print("Compiling the model...")
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # --- Train the Model ---
    print(f"Training the model for {EPOCHS} epochs...")
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS
    )

    # --- Save Model + Classes ---
    print("Saving the model and class names...")

    model.save('crop_disease_model.keras')   # recommended instead of .h5

    with open('class_names.pkl', 'wb') as f:
        pickle.dump(class_names, f)

    print("Model training and saving complete!")


if __name__ == '__main__':
    main()
