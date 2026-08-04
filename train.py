#!/usr/bin/env python3
"""
Smoke Color Detection System - Training Script
Trains a Convolutional Neural Network (CNN) to classify smoke colors.
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.metrics import Precision, Recall, AUC, TopKCategoricalAccuracy
from sklearn.utils.class_weight import compute_class_weight


def parse_args():
    parser = argparse.ArgumentParser(description="Train Smoke Color Detection CNN Model")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="dataset",
        help="Path to the dataset directory containing subfolders for each color class"
    )
    parser.add_argument("--img-height", type=int, default=256, help="Target image height")
    parser.add_argument("--img-width", type=int, default=256, help="Target image width")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument(
        "--model-output",
        type=str,
        default="smoke-color-model.h5",
        help="Output path to save the trained model"
    )
    return parser.parse_args()


def plot_all_metrics(history, output_dir="plots"):
    """Plot and save individual metric graphs across epochs."""
    os.makedirs(output_dir, exist_ok=True)
    metrics = list(history.history.keys())

    for metric in metrics:
        plt.figure(figsize=(8, 5))
        plt.plot(history.history[metric], label=f'{metric}', marker='o')
        plt.title(f'{metric} Over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel(metric)
        plt.grid(True)
        plt.legend()
        save_path = os.path.join(output_dir, f"{metric}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"📊 Saved plot: {save_path}")


def train_model(dataset_path, img_height, img_width, batch_size, epochs, model_output):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset path '{dataset_path}' not found. Please provide a valid directory "
            f"with class subfolders (black, blue, green, red, white)."
        )

    print(f"📂 Loading dataset from: {dataset_path}")

    # Data augmentation for training, simple scaling for validation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        brightness_range=[0.7, 1.3],
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)

    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    val_generator = val_datagen.flow_from_directory(
        dataset_path,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )

    # Compute class weights for handling class imbalance
    labels = train_generator.classes
    class_weights_arr = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    class_weights = dict(enumerate(class_weights_arr))
    print(f"⚖️ Computed Class Weights: {class_weights}")

    # Build CNN Architecture
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Flatten(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(train_generator.num_classes, activation='softmax')
    ])

    # Compile model with evaluation metrics
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            Precision(name='precision'),
            Recall(name='recall'),
            AUC(name='auc'),
            TopKCategoricalAccuracy(k=3, name='top3_acc')
        ]
    )

    model.summary()

    # Train model
    print(f"🚀 Starting training for {epochs} epochs...")
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        class_weight=class_weights
    )

    # Save trained model
    model.save(model_output)
    print(f"✅ Model saved successfully to: {model_output}")

    # Save metrics visualization
    plot_all_metrics(history)
    print("📊 All metric graphs saved.")


def main():
    args = parse_args()
    train_model(
        dataset_path=args.dataset_path,
        img_height=args.img_height,
        img_width=args.img_width,
        batch_size=args.batch_size,
        epochs=epochs if 'epochs' in locals() else args.epochs,
        model_output=args.model_output
    )


if __name__ == "__main__":
    main()
