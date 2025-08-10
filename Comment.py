#!/usr/bin/env python3
"""
fish_all_in_one.py
Single-file end-to-end script for Multiclass Fish Image Classification.

Usage examples:
# Prepare (unzip & create train/val):
python fish_all_in_one.py --mode prepare --dataset_zip ./Dataset.zip --output_dir ./data --val_split 0.2

# Train:
python fish_all_in_one.py --mode train --data_dir ./data --model resnet50 --epochs 15 --batch_size 32 --save_dir ./saved_models

# Evaluate:
python fish_all_in_one.py --mode evaluate --model_path ./saved_models/resnet50_best.h5 --data_dir ./data/val

# Predict single image:
python fish_all_in_one.py --mode predict --model_path ./saved_models/resnet50_best.h5 --image ./some_fish.jpg

# Serve a tiny web demo (Flask):
python fish_all_in_one.py --mode serve --model_path ./saved_models/resnet50_best.h5 --host 0.0.0.0 --port 8501
"""
import os
import argparse
import zipfile
import random
import shutil
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ML libs
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

from sklearn.metrics import classification_report, confusion_matrix
import itertools

# Minimal Flask server for demo
from flask import Flask, request, render_template_string, redirect, url_for

# -------------------------
# Utilities: dataset prep
# -------------------------
def unzip_dataset(zip_path, out_dir):
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    assert zip_path.exists(), f"Zip not found: {zip_path}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), 'r') as z:
        z.extractall(str(out_dir))
    print(f"Unzipped {zip_path} -> {out_dir}")

def create_train_val_split(data_root, train_dir, val_dir, val_split=0.2, seed=42):
    """
    Expects data_root contains class folders each with images.
    Creates train_dir/class and val_dir/class with split.
    """
    data_root = Path(data_root)
    train_dir = Path(train_dir)
    val_dir = Path(val_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    classes = [d for d in data_root.iterdir() if d.is_dir()]
    if not classes:
        raise ValueError(f"No class folders found in {data_root}. Each class should be a folder of images.")
    for cls in classes:
        imgs = [p for p in cls.iterdir() if p.is_file()]
        random.shuffle(imgs)
        n_val = int(len(imgs) * val_split)
        val_imgs = imgs[:n_val]
        train_imgs = imgs[n_val:]
        # make class dirs
        (train_dir/cls.name).mkdir(parents=True, exist_ok=True)
        (val_dir/cls.name).mkdir(parents=True, exist_ok=True)
        for p in train_imgs:
            shutil.copy2(p, train_dir/cls.name/p.name)
        for p in val_imgs:
            shutil.copy2(p, val_dir/cls.name/p.name)
    print(f"Created train ({train_dir}) and val ({val_dir}) splits from {data_root}")

# -------------------------
# Data generators
# -------------------------
def make_generators(train_dir, val_dir=None, target_size=(224,224), batch_size=32, seed=42):
    train_aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.05,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    val_aug = ImageDataGenerator(rescale=1./255)

    train_gen = train_aug.flow_from_directory(str(train_dir),
                                              target_size=target_size,
                                              batch_size=batch_size,
                                              class_mode='categorical',
                                              shuffle=True,
                                              seed=seed)
    if val_dir and os.path.isdir(str(val_dir)):
        val_gen = val_aug.flow_from_directory(str(val_dir),
                                              target_size=target_size,
                                              batch_size=batch_size,
                                              class_mode='categorical',
                                              shuffle=False)
    else:
        val_gen = None
    return train_gen, val_gen

# -------------------------
# Models
# -------------------------
def build_cnn(input_shape=(224,224,3), num_classes=10):
    inputs = layers.Input(shape=input_shape)
    x = layers.Rescaling(1./255)(inputs)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs, name='baseline_cnn')
    return model

def build_transfer(name='resnet50', input_shape=(224,224,3), num_classes=10, fine_tune=False):
    name = name.lower()
    if name == 'resnet50':
        base = tf.keras.applications.ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
        preprocess = tf.keras.applications.resnet.preprocess_input
    elif name == 'mobilenetv2':
        base = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    elif name == 'efficientnet':
        base = tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    else:
        raise ValueError("Unknown backbone")

    base.trainable = False
    inputs = layers.Input(shape=input_shape)
    x = layers.Lambda(lambda img: preprocess(img))(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs, name=f"transfer_{name}")

    if fine_tune:
        # Unfreeze last N layers except BatchNorm
        for layer in base.layers[-30:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
    return model

# -------------------------
# Training & evaluation
# -------------------------
def train(args):
    train_dir = args.data_dir.rstrip('/') + '/train'
    val_dir = args.data_dir.rstrip('/') + '/val'
    target_size = (args.image_size, args.image_size)

    train_gen, val_gen = make_generators(train_dir, val_dir, target_size=target_size,
                                         batch_size=args.batch_size)
    num_classes = len(train_gen.class_indices)
    print("Found classes:", train_gen.class_indices)

    if args.model == 'cnn':
        model = build_cnn(input_shape=(args.image_size,args.image_size,3), num_classes=num_classes)
    else:
        model = build_transfer(name=args.model, input_shape=(args.image_size,args.image_size,3), num_classes=num_classes, fine_tune=args.fine_tune)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"{args.model}_best.h5")
    callbacks = [
        ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)
    ]

    history = model.fit(train_gen,
                        epochs=args.epochs,
                        validation_data=val_gen,
                        callbacks=callbacks)
    # save final model and class indices
    final_path = os.path.join(args.save_dir, f"{args.model}_final.h5")
    model.save(final_path)
    print("Model saved to", final_path)
    with open('class_indices.json','w') as f:
        json.dump(train_gen.class_indices, f)
    print("Saved class_indices.json")

    # plot training curves
    try:
        plt.figure(figsize=(8,4))
        plt.plot(history.history['accuracy'], label='train_acc')
        plt.plot(history.history['val_accuracy'], label='val_acc')
        plt.legend()
        plt.title('Accuracy')
        plt.savefig('training_accuracy.png')
        plt.close()
        plt.figure(figsize=(8,4))
        plt.plot(history.history['loss'], label='train_loss')
        plt.plot(history.history['val_loss'], label='val_loss')
        plt.legend()
        plt.title('Loss')
        plt.savefig('training_loss.png')
        plt.close()
        print("Saved training_accuracy.png and training_loss.png")
    except Exception as e:
        print("Could not save training plots:", e)

def evaluate(args):
    model = tf.keras.models.load_model(args.model_path)
    target_size = (args.image_size, args.image_size)
    # create val generator only
    _, val_gen = make_generators(None, args.data_dir, target_size=target_size, batch_size=32)
    if val_gen is None:
        raise ValueError("Validation generator could not be created. Ensure --data_dir points to validation directory.")
    preds = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes
    # load class indices if available
    labels = None
    if os.path.exists('class_indices.json'):
        with open('class_indices.json','r') as f:
            ci = json.load(f)
        labels = [k for k,v in sorted(ci.items(), key=lambda x:x[1])]
    print(classification_report(y_true, y_pred, target_names=labels))
    cm = confusion_matrix(y_true, y_pred)
    save_confusion_matrix(cm, labels, out_path='confusion_matrix.png')

def save_confusion_matrix(cm, labels, out_path='confusion_matrix.png'):
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    if labels:
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels, rotation=45, ha='right')
        plt.yticks(tick_marks, labels)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print("Saved", out_path)

# -------------------------
# Prediction helper
# -------------------------
def predict_image(model_path, image_path, image_size=224, top_k=3):
    model = tf.keras.models.load_model(model_path)
    img = load_img(image_path, target_size=(image_size,image_size))
    x = img_to_array(img)/255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)[0]
    top_idx = preds.argsort()[-top_k:][::-1]
    labels = None
    if os.path.exists('class_indices.json'):
        with open('class_indices.json','r') as f:
            ci = json.load(f)
        labels = {v:k for k,v in ci.items()}
    out = []
    for i in top_idx:
        label = labels[str(i)] if labels and str(i) in labels else str(i)
        out.append((label, float(preds[i])))
    return out

# -------------------------
# Flask demo server
# -------------------------
FLASK_HTML = """
<!doctype html>
<title>Fish Classifier Demo</title>
<h1>Upload an image of a fish</h1>
<form method=post enctype=multipart/form-data>
  <input type=file name=file accept="image/*">
  <input type=submit value=Upload>
</form>
{% if preds %}
  <h2>Predictions</h2>
  <ul>
  {% for p, c in preds %}
    <li><b>{{p}}</b>: {{'%.3f'|format(c)}}</li>
  {% endfor %}
  </ul>
  <img src="{{img_url}}" style="max-width:400px;">
{% endif %}
"""

def serve(args):
    model_path = args.model_path
    if not os.path.exists(model_path):
        raise ValueError("Model path not found. Train and provide --model_path")
    app = Flask(__name__)
    # keep model in closure
    model = tf.keras.models.load_model(model_path)
    # load labels
    labels = None
    if os.path.exists('class_indices.json'):
        with open('class_indices.json','r') as f:
            ci = json.load(f)
        labels = {int(v):k for k,v in ci.items()}

    @app.route('/', methods=['GET','POST'])
    def index():
        preds = None
        img_url = None
        if request.method == 'POST':
            f = request.files.get('file')
            if f:
                save_path = os.path.join('tmp_upload.jpg')
                f.save(save_path)
                # predict
                out = predict_image(model_path, save_path, image_size=args.image_size, top_k=5)
                preds = out
                img_url = url_for('static', filename='tmp_upload.jpg')
                # move file into static for serving
                static_dir = os.path.join(app.root_path, 'static')
                os.makedirs(static_dir, exist_ok=True)
                shutil.copy2(save_path, os.path.join(static_dir, 'tmp_upload.jpg'))
        return render_template_string(FLASK_HTML, preds=preds, img_url=img_url)

    print(f"Starting demo server on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)

# -------------------------
# Argparse and main
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', type=str, choices=['prepare','train','evaluate','predict','serve'], required=True,
                   help='Mode to run the script in')
    # prepare
    p.add_argument('--dataset_zip', type=str, default='./Dataset.zip', help='Path to Dataset.zip (for prepare)')
    p.add_argument('--output_dir', type=str, default='./data', help='Output dir for prepare (root)')
    p.add_argument('--val_split', type=float, default=0.2, help='Validation split fraction')
    # train/eval
    p.add_argument('--data_dir', type=str, default='./data', help='Data root (has train/val) or val dir for evaluate')
    p.add_argument('--model', type=str, choices=['cnn','resnet50','mobilenetv2','efficientnet'], default='resnet50')
    p.add_argument('--image_size', type=int, default=224)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--save_dir', type=str, default='./saved_models')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--fine_tune', action='store_true')
    p.add_argument('--model_path', type=str, default='', help='Path to saved model for evaluate/predict/serve')
    p.add_argument('--image', type=str, default='', help='Image path for single prediction')
    # serve
    p.add_argument('--host', type=str, default='0.0.0.0')
    p.add_argument('--port', type=int, default=8501)
    return p.parse_args()

def main():
    args = parse_args()
    if args.mode == 'prepare':
        # unzip and create train/val if needed
        if not os.path.exists(args.output_dir) or not any(Path(args.output_dir).iterdir()):
            unzip_dataset(args.dataset_zip, args.output_dir)
        # detect whether structure is data_root/class/* or already has train/val
        root = Path(args.output_dir)
        # If train/val exist, skip splitting
        if (root/'train').exists() and (root/'val').exists():
            print("Found train/ and val/ under", root)
        else:
            # find top-level class folders (after unzip the dataset might be in a single folder)
            # If the unzip produced a single folder, try to use it
            # choose the first directory containing many class subfolders
            candidates = [d for d in root.iterdir() if d.is_dir()]
            # If dataset had nested root folder like data/<dataset_root>/<class> try to find classes
            dataset_root = None
            for c in candidates:
                sub = [x for x in c.iterdir() if x.is_dir()]
                if sub:
                    # found nested
                    # check whether sub are images or class folders; we'll assume sub contains class folders
                    dataset_root = c
                    break
            if dataset_root is None:
                # fallback: assume root itself has class folders
                dataset_root = root
            # now create train/val
            create_train_val_split(dataset_root, root/'train', root/'val', val_split=args.val_split)
        print("Prepare finished.")
    elif args.mode == 'train':
        train(args)
    elif args.mode == 'evaluate':
        if not args.model_path:
            raise ValueError("--model_path required for evaluate")
        evaluate(args)
    elif args.mode == 'predict':
        if not args.model_path or not args.image:
            raise ValueError("--model_path and --image required for predict")
        out = predict_image(args.model_path, args.image, image_size=args.image_size, top_k=5)
        print("Top predictions:")
        for label, conf in out:
            print(f"{label}: {conf:.4f}")
    elif args.mode == 'serve':
        if not args.model_path:
            raise ValueError("--model_path is required for serve")
        serve(args)
    else:
        raise ValueError("Unknown mode")

if __name__ == "__main__":
    main()
