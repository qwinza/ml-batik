import os
import shutil
import random
import tensorflow as tf
from PIL import Image


def save_preprocessed_image(src_path, dst_path, img_size):
    """
    Membaca gambar dari src_path,
    lalu melakukan resize dan grayscale,
    kemudian menyimpan hasilnya ke dst_path.
    """

    try:
        image = Image.open(src_path)

        # Konversi ke grayscale
        image = image.convert("L")

        # Resize gambar
        image = image.resize(img_size)

        # Simpan hasil preprocessing
        image.save(dst_path)

    except Exception as e:
        print(f"Gagal memproses gambar: {src_path}")
        print(f"Error: {e}")


def preprocess_image():

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    dataset_dir = os.path.join(BASE_DIR, "raw_dataset")
    output_dir = os.path.join(BASE_DIR, "preprocessed")

    # Folder train dan test
    train_dir = os.path.join(output_dir, "train")
    test_dir = os.path.join(output_dir, "test")

    # PARAMETER
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    TRAIN_RATIO = 0.8

    # CEK DATASET
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {dataset_dir}")

    # HAPUS HASIL PREPROCESS LAMA
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # SPLIT DATASET 80:20
    # RESIZE + GRAYSCALE
    # SIMPAN KE FOLDER HASIL SPLIT
    class_names = os.listdir(dataset_dir)

    for class_name in class_names:
        class_path = os.path.join(dataset_dir, class_name)

        # Lewati jika bukan folder
        if not os.path.isdir(class_path):
            continue

        # Ambil file gambar saja
        images = [
            img for img in os.listdir(class_path)
            if img.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]

        # Acak dataset
        random.shuffle(images)

        # Hitung index split 80:20
        split_index = int(len(images) * TRAIN_RATIO)

        train_images = images[:split_index]
        test_images = images[split_index:]

        # Buat folder kelas di train dan test
        train_class_dir = os.path.join(train_dir, class_name)
        test_class_dir = os.path.join(test_dir, class_name)

        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(test_class_dir, exist_ok=True)

        # Proses gambar train
        for image_name in train_images:
            src_path = os.path.join(class_path, image_name)
            dst_path = os.path.join(train_class_dir, image_name)

            save_preprocessed_image(src_path, dst_path, IMG_SIZE)

        # Proses gambar test
        for image_name in test_images:
            src_path = os.path.join(class_path, image_name)
            dst_path = os.path.join(test_class_dir, image_name)

            save_preprocessed_image(src_path, dst_path, IMG_SIZE)

        print(f"Kelas {class_name}:")
        print(f"  Train: {len(train_images)} gambar")
        print(f"  Test : {len(test_images)} gambar")

    print("\nSplit, resize, dan grayscale selesai!")

    # LOAD DATASET DENGAN TENSORFLOW
    train_data = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_data = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Kelas:", train_data.class_names)

    # NORMALISASI 0 - 1
    train_data = train_data.map(lambda x, y: (x / 255.0, y))
    test_data = test_data.map(lambda x, y: (x / 255.0, y))

    print("Normalisasi selesai!")

    # CEK HASIL NORMALISASI
    for images, labels in train_data.take(1):
        print("Shape:", images.shape)
        print("Nilai minimum:", images.numpy().min())
        print("Nilai maksimum:", images.numpy().max())

    return train_data, test_data


# Jalankan preprocessing
if __name__ == "__main__":
    train_data, test_data = preprocess_image()