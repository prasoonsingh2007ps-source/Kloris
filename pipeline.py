import tensorflow as tf
import matplotlib.pyplot as plt

IMAGE_SIZE = 256
BATCH_SIZE = 32

# Load dataset from folder structure
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

class_names = dataset.class_names

print("\nClasses:")
print(class_names)

# Split into train, validation, and test sets
dataset_size = len(dataset)

train_size = int(0.8 * dataset_size)
val_size = int(0.1 * dataset_size)

train_ds = dataset.take(train_size)
val_ds = dataset.skip(train_size).take(val_size)
test_ds = dataset.skip(train_size + val_size)

print("\nDataset Split:")
print("Total batches:", dataset_size)
print("Train batches:", len(train_ds))
print("Validation batches:", len(val_ds))
print("Test batches:", len(test_ds))

# Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomFlip("vertical"),
    tf.keras.layers.RandomRotation(0.1)
])

# Optimize data loading
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

# Display sample images
for images, labels in dataset.take(1):

    print("\nImages shape:", images.shape)
    print("Labels shape:", labels.shape)

    plt.figure(figsize=(10, 10))

    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)

        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[labels[i]])
        plt.axis("off")

    plt.show()

# Display augmented versions of the same image
for images, labels in dataset.take(1):

    image = images[0]

    plt.figure(figsize=(8, 8))

    for i in range(9):

        ax = plt.subplot(3, 3, i + 1)

        augmented = data_augmentation(
            tf.expand_dims(image, 0)
        )

        plt.imshow(
            augmented[0].numpy().astype("uint8")
        )

        plt.axis("off")

    plt.show()