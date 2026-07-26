from datetime import date
import numpy as np
import pandas as pd
import os
from pickle import dump
from keras.callbacks import ModelCheckpoint, LearningRateScheduler
from keras.models import Model, load_model
from keras.layers import Dropout, Dense, Conv1D, Input, Reshape, Permute, Add, Flatten, BatchNormalization, Activation
from keras import backend as K
from pathlib import Path
import time
from keras.regularizers import l2
import tensorflow as tf
import random
from sklearn.model_selection import StratifiedKFold, KFold
import shutil

# Ensure directory exists
os.makedirs("models/experiments/1dcnnexp", exist_ok=True)
os.makedirs("models/1dcnn/1m", exist_ok=True)

from keras.layers import Reshape

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = BASE_DIR / "datasets" / "cc" / "1M"

X = pd.read_csv(DATASET_DIR / "CCdataset-new-4.csv", header=None, dtype=str)
Y = pd.read_csv(DATASET_DIR / "CClabel-new-4.csv", header=None)

bs = 1024
wdir = './freshly_trained_nets/'
os.makedirs(wdir, exist_ok=True)

# Reverted to standard Adam optimizer globally
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

print("=" * 60)
print("Experiment Configuration")
print(f"Optimizer      : {type(optimizer).__name__}")
print(f"Batch Size     : {bs}")
print(f"Learning Rate  : {optimizer.learning_rate.numpy()}")
print("=" * 60)


def cyclic_lr(num_epochs, high_lr, low_lr):
    res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr)
    return res

def make_checkpoint(date):
    res = ModelCheckpoint(date, monitor='val_loss', save_best_only=True)
    return res

def make_resnet(num_blocks=1, num_filters=32, num_outputs=1, d1=640, d2=640, word_size=320, ks=3, depth=10, reg_param=0.0001, final_activation='sigmoid'):
    inp = Input(shape=(num_blocks * word_size * 2,))
    rs = Reshape((2 * num_blocks, word_size))(inp)
    perm = Permute((2, 1))(rs)
    
    conv0 = Conv1D(num_filters, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm)
    conv0 = BatchNormalization()(conv0)
    conv0 = Activation('relu')(conv0)
    
    shortcut = conv0
    for i in range(depth):
        conv1 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut)
        conv1 = BatchNormalization()(conv1)
        conv1 = Activation('relu')(conv1)
        
        conv2 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(conv1)
        conv2 = BatchNormalization()(conv2)
        
        shortcut = Add()([shortcut, conv2])
        shortcut = Activation('relu')(shortcut)
        
        
    flat1 = Flatten()(shortcut)
    dense1 = Dense(d1, kernel_regularizer=l2(reg_param))(flat1)
    dense1 = BatchNormalization()(dense1)
    dense1 = Activation('relu')(dense1)
    
    dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Activation('relu')(dense2)
    
    dense3 = Dense(d1, kernel_regularizer=l2(reg_param))(dense2)
    dense3 = BatchNormalization()(dense3)
    dense3 = Activation('relu')(dense3)
    
    out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense3)
    model = Model(inputs=inp, outputs=out)
    
    return model

def train_ascon_distinguisher(num_epochs, num_rounds=7, depth=3):
    start_time = time.time()
    
    X = pd.read_csv(DATASET_DIR / "CCdataset-new-4.csv", header=None, dtype=str)
    Y = pd.read_csv(DATASET_DIR / "CClabel-new-4.csv", header=None)
    print("Raw X shape:", X.shape)
    print("Raw Y shape:", Y.shape)
    
    X = np.array([[int(bit) for bit in row] for row in X[0]], dtype=np.uint8)
    Y = np.array(Y, dtype=np.uint8).reshape(-1, 1)
    
    kf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)
    
    best_val_accuracy = -float("inf")
    best_train_accuracy = 0
    best_fold = 0
    i = 1
    
    for train_index, test_index in kf.split(X, Y):
        print("Fitting the model on Fold : ", i)
        X_train, X_test = X[train_index], X[test_index]
        Y_train, Y_test = Y[train_index], Y[test_index]

        net = make_resnet(depth=depth, reg_param=10**-5)
        
        # Reverted to standard Adam optimizer inside training loop
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

        net.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['acc']
        )
        
        check = make_checkpoint(wdir + 'KFoldTempModel.h5')
        h = net.fit(X_train, Y_train, epochs=num_epochs, batch_size=bs, callbacks=[check], verbose=1, validation_data=(X_test, Y_test))
        
        current_train_key = "accuracy" if "accuracy" in h.history else "acc"
        current_val_key = f"val_{current_train_key}"
        
        kfold_val_accuracy = h.history[current_val_key][-1] if current_val_key in h.history else None

        if best_val_accuracy < kfold_val_accuracy:
            shutil.copyfile(
                wdir + 'KFoldTempModel.h5',
                wdir + 'BestModel.h5'
            )
            best_fold=i
            best_epoch = np.argmax(h.history[current_val_key])
            kfold_val_accuracy = h.history[current_val_key][best_epoch]
            best_train_accuracy = h.history[current_train_key][best_epoch]
            best_val_accuracy = h.history[current_val_key][best_epoch]
        del net
        i += 1
              
    del X, Y

    runtime = time.time() - start_time
    
    model = load_model(wdir + 'BestModel.h5', compile=False)
    model_json = model.to_json()
    
    with open("models/experiments/1dcnnexp/model_ascon_PC-3-1dcnn.json", "w") as json_file:
        json_file.write(model_json)
        
    model.save_weights("models/experiments/1dcnnexp/model_ascon_PC-3-1dcnn.weights.h5")
    print("Saved model to disk")

    train_acc_key = "accuracy" if "accuracy" in h.history else "acc"
    val_acc_key = f"val_{train_acc_key}"

    metrics_path = BASE_DIR / "models" / "experiments" / "1dcnnexp" / "metrics.txt"

    print("=" * 60)
    print("Writing metrics...")
    print("Best Fold:", best_fold)
    print("Best Train Accuracy:", best_train_accuracy)
    print("Best Validation Accuracy:", best_val_accuracy)
    print("Metrics Path:", metrics_path)
    print("=" * 60)

    with open(metrics_path, "w") as f:
        f.write("===== Experiment Summary =====\n\n")
        f.write(f"Best Fold: {best_fold}\n")
        f.write(f"Best Training Accuracy: {best_train_accuracy:.6f}\n")
        f.write(f"Best Validation Accuracy: {best_val_accuracy:.6f}\n")
        f.write(f"Runtime: {runtime:.2f} seconds\n\n")

        f.write("===== Final Fold =====\n\n")
        f.write(f"Training Accuracy: {h.history[train_acc_key][-1]:.6f}\n")
        f.write(f"Validation Accuracy: {h.history[val_acc_key][-1]:.6f}\n")
        f.write(f"Training Loss: {h.history['loss'][-1]:.6f}\n")
        f.write(f"Validation Loss: {h.history['val_loss'][-1]:.6f}\n")
        
    return model, h

train_ascon_distinguisher(5)