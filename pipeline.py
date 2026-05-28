import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# ML/DL Libraries
import tensorflow as tf
import keras
from keras import layers, models, optimizers, metrics
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, recall_score

# Set plotting style
sns.set_theme(style="white")
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'font.family': 'sans-serif'
})

def get_image_dataframe(dataset_dir):
    """Gathers all image paths and labels into a pandas DataFrame."""
    image_paths = []
    labels = []
    
    classes = ['Tuberculosis', 'Normal']
    for cls in classes:
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.exists(cls_dir):
            continue
        for filename in os.listdir(cls_dir):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(cls_dir, filename))
                labels.append(cls)
                
    df = pd.DataFrame({
        'image_path': image_paths,
        'label': labels
    })
    print(f"Dataframe loaded: Total images = {df.shape[0]}")
    print(df['label'].value_counts())
    return df

def split_and_create_generators(df, batch_size=16):
    """Splits dataframe into Train (80%), Val (10%), and Test (10%), and creates data generators."""
    # Split: Train (80%) vs Temp (20%) stratified
    train_df, temp_df = train_test_split(
        df, test_size=0.20, stratify=df['label'], random_state=42
    )
    
    # Split Temp into Val (10% of total) and Test (10% of total) stratified
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df['label'], random_state=42
    )
    
    print(f"Dataset split sizes: Train = {train_df.shape[0]}, Val = {val_df.shape[0]}, Test = {test_df.shape[0]}")
    
    # Define Image Generators
    # Train Generator has augmentations
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        horizontal_flip=True,
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    
    # Val/Test has no augmentations (only rescaling)
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col='image_path',
        y_col='label',
        target_size=(224, 224),
        class_mode='binary',
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )
    
    val_generator = val_test_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col='image_path',
        y_col='label',
        target_size=(224, 224),
        class_mode='binary',
        batch_size=batch_size,
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='image_path',
        y_col='label',
        target_size=(224, 224),
        class_mode='binary',
        batch_size=batch_size,
        shuffle=False
    )
    
    # Compute Class Weights to balance loss contribution
    # Normal = 0, Tuberculosis = 1 in Keras class mapping
    class_indices = train_generator.class_indices
    print(f"Class indices mapping: {class_indices}")
    
    # Map text labels to integers for sklearn utility
    y_train_int = train_df['label'].map(class_indices).values
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_int),
        y=y_train_int
    )
    class_weights = {0: weights[0], 1: weights[1]}
    print(f"Calculated class weights: {class_weights}")
    
    return train_generator, val_generator, test_generator, class_weights, test_df

def build_resnet50_model():
    """Builds transfer learning ResNet50 classifier using Keras Functional API."""
    print("Building model architecture...")
    
    # 1. Base Pre-trained ResNet50
    base_model = keras.applications.ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze the base initially
    base_model.trainable = False
    
    # 2. Top Layers Construction (Functional API)
    inputs = keras.Input(shape=(224, 224, 3))
    # We call base_model in inference mode (training=False) to preserve BatchNorm stats
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs)
    
    # Compile
    optimizer = optimizers.Adam(learning_rate=0.0001)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', metrics.AUC(name='auc')]
    )
    
    model.summary()
    return model, base_model

def generator_to_dataset(generator):
    """Wraps a legacy ImageDataGenerator DataFrameIterator into a tf.data.Dataset for Keras 3 compatibility."""
    steps = len(generator)
    def g():
        for _ in range(steps):
            x, y = next(generator)
            yield x, y
            
    output_signature = (
        tf.TensorSpec(shape=(None, 224, 224, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.float32)
    )
    dataset = tf.data.Dataset.from_generator(
        g, 
        output_signature=output_signature
    ).repeat()
    return dataset, steps

def train_model(model, base_model, train_gen, val_gen, class_weights):
    """Executes the two-phase training protocol."""
    # Convert generators to tf.data.Datasets for Keras 3 compatibility with class_weight
    train_ds, train_steps = generator_to_dataset(train_gen)
    val_ds, val_steps = generator_to_dataset(val_gen)
    
    # Callbacks
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6
    )
    
    # Phase 1: Feature Extraction
    print("\n--- Phase 1: Training Head Layers (ResNet50 Base Frozen) ---")
    history_phase1 = model.fit(
        train_ds,
        steps_per_epoch=train_steps,
        epochs=15,
        validation_data=val_ds,
        validation_steps=val_steps,
        class_weight=class_weights,
        callbacks=[early_stop, reduce_lr]
    )
    
    # Phase 2: Fine-Tuning
    print("\n--- Phase 2: Unfreezing Last 20 Layers of ResNet50 Base ---")
    base_model.trainable = True
    # Freeze all layers except the last 20
    for layer in base_model.layers[:-20]:
        layer.trainable = False
        
    # Recompile with very low learning rate
    optimizer = optimizers.Adam(learning_rate=0.00001)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', metrics.AUC(name='auc')]
    )
    
    # Train for 10 more epochs
    history_phase2 = model.fit(
        train_ds,
        steps_per_epoch=train_steps,
        epochs=10,
        validation_data=val_ds,
        validation_steps=val_steps,
        class_weight=class_weights,
        callbacks=[early_stop, reduce_lr]
    )
    
    # Combine histories for plotting
    combined_history = {}
    for key in history_phase1.history.keys():
        combined_history[key] = history_phase1.history[key] + history_phase2.history[key]
        
    return model, combined_history

def evaluate_model(model, test_gen, test_df, history, output_dir):
    """Calculates all diagnostic metrics and exports evaluation charts."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Plot Training History
    print("Generating training curves...")
    epochs = range(1, len(history['accuracy']) + 1)
    
    # Accuracy Curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['accuracy'], 'b-o', label='Training Accuracy')
    plt.plot(epochs, history['val_accuracy'], 'r-x', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy', weight='bold', pad=15)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'accuracy_curve.png'), dpi=300)
    plt.close()
    
    # Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['loss'], 'b-o', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r-x', label='Validation Loss')
    plt.title('Training and Validation Loss', weight='bold', pad=15)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=300)
    plt.close()
    
    # 2. Get predictions on Test set
    print("Evaluating model on Test Set...")
    test_gen.reset()
    y_true = test_gen.classes
    y_probs = model.predict(test_gen).flatten()
    y_pred = (y_probs > 0.5).astype(int)
    
    # Classification Report
    print("\n--- Test Set Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Tuberculosis']))
    
    # 3. Confusion Matrix Heatmap
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Normal (Class 0)', 'Tuberculosis (Class 1)'],
                yticklabels=['Normal (Class 0)', 'Tuberculosis (Class 1)'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title('Chest X-Ray Confusion Matrix', weight='bold', pad=15)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # 4. ROC Curve with AUC Score
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, color='#E63946', label=f"ResNet50 Transfer Model (AUC = {roc_auc:.3f})", linewidth=2.5)
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Guess')
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel('False Positive Rate (1 - Specificity)', weight='semibold', labelpad=8)
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', weight='semibold', labelpad=8)
    plt.title('Tuberculosis Detection ROC Curve', weight='bold', pad=15)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'), dpi=300)
    plt.close()
    
    # Sensitivity (Recall for TB class / positive class)
    sensitivity = recall_score_tb = recall_score(y_true, y_pred)  # since binary, positive class is 1 (TB)
    print(f"Sensitivity (Recall for TB Class): {sensitivity*100:.2f}%")
    print(f"ROC-AUC Score: {roc_auc*100:.2f}%")
    
    return sensitivity, roc_auc

def make_gradcam_heatmap(img_array, model, base_model, last_conv_layer_name):
    """Generates a Grad-CAM heatmap overlay for a chest X-ray image."""
    # Find nested ResNet50 base model
    resnet_layer = model.get_layer(base_model.name)
    last_conv_layer = resnet_layer.get_layer(last_conv_layer_name)
    
    # Model mapping base inputs to conv activations & final base outputs
    resnet_grad_model = keras.models.Model(
        [resnet_layer.input], [last_conv_layer.output, resnet_layer.output]
    )
    
    # Reconstruct top layer chaining dynamically via slicing
    resnet_idx = model.layers.index(resnet_layer)
    head_inputs = keras.Input(shape=resnet_layer.output.shape[1:])
    x = head_inputs
    for l in model.layers[resnet_idx+1:]:
        x = l(x)
    head_model = keras.models.Model(head_inputs, x)
    
    # Compute gradients of Tuberculosis output w.r.t final conv activations
    with tf.GradientTape() as tape:
        conv_outputs, resnet_features = resnet_grad_model(img_array)
        predictions = head_model(resnet_features)
        # Class channel for Tuberculosis (Class 1 / Sigmoid output index 0)
        class_channel = predictions[:, 0]
        
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Apply ReLU and normalize
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
        
    return heatmap.numpy()

def generate_and_save_gradcam(model, base_model, test_df, output_dir):
    """Executes Grad-CAM and saves side-by-side visualization overlays."""
    gradcam_dir = os.path.join(output_dir, 'gradcam_samples')
    os.makedirs(gradcam_dir, exist_ok=True)
    
    # Choose 2 samples from TB positive class
    tb_samples = test_df[test_df['label'] == 'Tuberculosis'].head(2)['image_path'].tolist()
    
    print("\nGenerating Grad-CAM overlays for Tuberculosis samples...")
    for idx, path in enumerate(tb_samples):
        # Load and preprocess image
        img = cv2.imread(path)
        img_resized = cv2.resize(img, (224, 224))
        img_normalized = img_resized.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        # Make heatmap
        heatmap = make_gradcam_heatmap(img_batch, model, base_model, 'conv5_block3_out')
        
        # Resize heatmap to match original image size
        heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        # Convert heatmap to RGB colors (jet colormap)
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        
        # Superimpose heatmap onto original image
        superimposed_img = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
        
        # Save side-by-side comparison
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original Chest X-Ray', weight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
        axes[1].set_title('Grad-CAM Heatmap Activation Overlay', weight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(gradcam_dir, f"tb_gradcam_{idx+1}.png"), dpi=300)
        plt.close()
        
    print(f"Grad-CAM samples successfully saved in: {gradcam_dir}")

def predict_xray(image_path, model, threshold=0.5):
    """Automated screening prediction workflow."""
    img = cv2.imread(image_path)
    img_resized = cv2.resize(img, (224, 224))
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    prob = model.predict(img_batch)[0][0]
    label = "TB Positive" if prob > threshold else "Normal"
    confidence = prob if prob > threshold else 1 - prob
    return label, round(confidence * 100, 2)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'dataset')
    model_dir = os.path.join(base_dir, 'models')
    output_dir = os.path.join(base_dir, 'outputs')
    
    # 1. Gather Data Paths
    df = get_image_dataframe(dataset_dir)
    
    # 2. Split and Create Generators
    train_gen, val_gen, test_gen, class_weights, test_df = split_and_create_generators(df)
    
    # 3. Build Model
    model, base_model = build_resnet50_model()
    
    # 4. Train Model
    model, history = train_model(model, base_model, train_gen, val_gen, class_weights)
    
    # 5. Evaluate Model
    sensitivity, roc_auc = evaluate_model(model, test_gen, test_df, history, output_dir)
    
    # 6. Generate Grad-CAM overlays
    generate_and_save_gradcam(model, base_model, test_df, output_dir)
    
    # 7. Serialize final model
    print("\nSerializing ResNet50 model to models/ ...")
    os.makedirs(model_dir, exist_ok=True)
    model.save(os.path.join(model_dir, 'tb_detection_resnet50.keras'))
    
    print("\nTB Deep Learning Pipeline executed successfully!")

if __name__ == "__main__":
    main()
