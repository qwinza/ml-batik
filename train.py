# import os
# import joblib
# import numpy as np
# from sklearn.model_selection import train_test_split

# # Import from our modular structure
# from src.preprocessing import load_data
# from src.features import build_vocabulary, image_to_histogram, N_CLUSTERS
# from src.classifier import train_lvq, evaluate_model

# # Configuration
# DATASET_PATH = 'dataset/'
# MODEL_SAVE_PATH = 'saved_models/'

# def train_pipeline():
#     # 1. Load Data
#     print("--- Phase 1: Loading Data ---")
#     images, labels, class_names = load_data(DATASET_PATH)
    
#     if not images:
#         print(f"Error: No images found in {DATASET_PATH}. Please check the folder structure.")
#         return

#     print(f"Loaded {len(images)} images across {len(class_names)} classes.")

#     # 2. Build BoVW Vocabulary (KMeans)
#     print("\n--- Phase 2: Building Vocabulary (BoVW) ---")
#     kmeans = build_vocabulary(images, n_clusters=N_CLUSTERS)
    
#     # 3. Create Feature Histograms
#     print("\n--- Phase 3: Creating Feature Histograms ---")
#     X = np.array([image_to_histogram(img, kmeans) for img in images])
#     y = labels

#     # 4. Train/Test Split
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#     # 5. Train LVQ
#     print("\n--- Phase 4: Training Classifier (LVQ) ---")
#     lvq = train_lvq(X_train, y_train)

#     # 6. Evaluate
#     accuracy, _ = evaluate_model(lvq, X_test, y_test)
#     print(f"Test Accuracy: {accuracy * 100:.2f}%")

#     # 7. Save Models
#     os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
#     joblib.dump(kmeans, os.path.join(MODEL_SAVE_PATH, 'kmeans.pkl'))
#     joblib.dump(lvq, os.path.join(MODEL_SAVE_PATH, 'lvq.pkl'))
#     joblib.dump(class_names, os.path.join(MODEL_SAVE_PATH, 'class_names.pkl'))
    
#     print(f"\nSuccess! Models saved to {MODEL_SAVE_PATH}")

# if __name__ == "__main__":
#     train_pipeline()
