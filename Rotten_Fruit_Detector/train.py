import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, models

fresh_dir = os.path.join("dataset", "fresh")
rotten_dir = os.path.join("dataset", "rotten")

fresh_imgs = [f for f in os.listdir(fresh_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
rotten_imgs = [f for f in os.listdir(rotten_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if len(fresh_imgs) == 0 or len(rotten_imgs) == 0:
    print("ERROR: Dataset missing!")
    print(f"Found {len(fresh_imgs)} images in dataset/fresh and {len(rotten_imgs)} images in dataset/rotten.")
    print("Please add fresh fruit images to 'dataset/fresh' and rotten fruit images to 'dataset/rotten' before running.")
    sys.exit(1)

print(f"Loaded {len(fresh_imgs)} fresh images and {len(rotten_imgs)} rotten images.")

train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(128, 128),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(128, 128),
    batch_size=32
)

model = models.Sequential([
    layers.Rescaling(1.0 / 255, input_shape=(128, 128, 3)),
    layers.Conv2D(16, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=5)

model.save("fruit_model.h5")
print("Training complete! Saved fruit_model.h5")
