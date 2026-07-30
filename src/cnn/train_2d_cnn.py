import numpy as np
import pandas as pd

#from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint, LearningRateScheduler
from keras.models import Model, load_model
#from tensorflow.keras.optimizers import Adam
from keras.layers import Dropout, Dense, Conv2D, Input, Reshape, Permute, Add, Flatten, BatchNormalization, Activation
from keras import backend as K
from keras.regularizers import l2
import time

import tensorflow as tf

np.random.seed(42)
tf.random.set_seed(42)

from sklearn.model_selection import KFold
import os

import shutil

from pathlib import Path
# ===============================
# Dataset Configuration
# ===============================
DATASET = "1k"      # Options: 1k, 10k, 100k, 1M

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets for amrita paper" / "cc" / DATASET

CHECKPOINT_DIR = BASE_DIR / "temp"
CHECKPOINT_DIR.mkdir(exist_ok=True)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

print(f"Using dataset: {DATASET}")
print(f"Dataset path: {DATASET_DIR}")

bs = 5000


def cyclic_lr(num_epochs, high_lr, low_lr):
  res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr)
  return(res)

def make_checkpoint(datei):
  res = ModelCheckpoint(datei, monitor='val_loss', save_best_only = True)
  return(res)

def make_resnet(group_size=1, num_blocks=1, num_filters=32, num_outputs=1, d1=640, d2=640, word_size=320, ks=5, depth=5, reg_param=0.001, final_activation='sigmoid'):
  #Input and preprocessing layers
  inp = Input(shape=(group_size * 2 * num_blocks * word_size, ))          # (-1, 2 * 2 * 4 * 64)
  rs = Reshape((group_size, 2 * num_blocks, word_size))(inp)      # (-1, 2, 8, 64)
  perm = Permute((1, 3, 2))(rs)         # (-1, 2, 64, 8)
  #add a single residual layer that will expand the data to num_filters channels
  #this is a bit-sliced layer
  conv0 = Conv2D(num_filters, kernel_size=1, strides=1, padding='same', kernel_regularizer=l2(reg_param))(perm);
  conv0 = BatchNormalization()(conv0);
  conv0 = Activation('relu')(conv0);

  #add residual blocks
  shortcut = conv0;
  for i in range(depth):
    conv1 = Conv2D(num_filters, kernel_size=ks, strides=1, padding='same', kernel_regularizer=l2(reg_param))(shortcut);
    conv1 = BatchNormalization()(conv1);
    conv1 = Activation('relu')(conv1);
    conv2 = Conv2D(num_filters, kernel_size=ks, strides=1, padding='same', kernel_regularizer=l2(reg_param))(conv1);
    conv2 = BatchNormalization()(conv2);
    conv2 = Activation('relu')(conv2);
    shortcut = Add()([shortcut, conv2]);
  #add prediction head
  flat1 = Flatten()(shortcut);
  dense1 = Dense(d1,kernel_regularizer=l2(reg_param))(flat1);
  dense1 = BatchNormalization()(dense1);
  dense1 = Activation('relu')(dense1);
  dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1);
  dense2 = BatchNormalization()(dense2);
  dense2 = Activation('relu')(dense2);
  dense3 = Dense(d2, kernel_regularizer=l2(reg_param))(dense2);
  dense3 = BatchNormalization()(dense3);
  dense3 = Activation('relu')(dense3);
  out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense3);
  model = Model(inputs=inp, outputs=out);
  # compute the number of network parameters
  model.summary()
  return(model);

def train_ascon_distinguisher(num_epochs, num_rounds=7, depth=1):
  print("Summary of the Model\n\n")
  net = make_resnet(depth=depth, reg_param=10**-5)
  net.summary()
  print("\n\n")
  start_time = time.time()
  #train and evaluate
  X = pd.read_csv(DATASET_DIR / "CCdataset-new-4.csv", header=None, dtype=str)
  Y = pd.read_csv(DATASET_DIR / "CClabel-new-4.csv", header=None) 
  if X.shape[1] == 1:
    # One column containing a 640-bit string
    X = np.array(
        [[int(bit) for bit in sample] for sample in X.iloc[:, 0]],
        dtype=np.uint8
    )
  else:
    # Already expanded into 640 columns
    X = X.astype(np.uint8).to_numpy()

  Y = np.array(Y, dtype=np.uint8).reshape(-1,1)

  print("Converted X shape:", X.shape)
  print("Converted Y shape:", Y.shape)
  kf = KFold(
    n_splits=6,
    shuffle=True,
    random_state=42
  )
  
  best_val_accuracy = -float("inf")
  best_train_accuracy = 0
  i=1
  for train_index, test_index in kf.split(X):
    print("\n\n\033[1;32mFitting the model on Fold : ",i,"\033[0m\n")
    X_train, X_test = X[train_index], X[test_index]
    Y_train, Y_test = Y[train_index], Y[test_index]

    #create the network
    net = make_resnet(depth=depth, reg_param=10**-5)
    net.compile(optimizer='adam',loss='mse',metrics=['acc'])
    #create learnrate schedule
    lr = LearningRateScheduler(cyclic_lr(10,0.002, 0.0001))
    #set up model checkpoint
    ckpt_path = CHECKPOINT_DIR / "KFoldTempModel.h5"
    check = make_checkpoint(str(ckpt_path))
    
    h = net.fit(X_train, Y_train, epochs=num_epochs, batch_size=bs,callbacks=[lr,check] , verbose=1, validation_data=(X_test, Y_test))

    print("======="*12, end="\n\n\n")
    print(h.history.keys())

    # determine validation accuracy for this fold
    if "val_accuracy" in h.history:
      kfold_val_accuracy = h.history["val_accuracy"][-1]
    elif "val_acc" in h.history:
      kfold_val_accuracy = h.history["val_acc"][-1]
    else:
      # if no validation accuracy metric, fall back to using -val_loss (smaller is better)
      # convert to a comparable score by negating loss
      kfold_val_accuracy = -h.history["val_loss"][-1]

    if best_val_accuracy < kfold_val_accuracy:
      best_fold = i
      best_model_path = CHECKPOINT_DIR / "BestModel.h5"
      temp_model_path = CHECKPOINT_DIR / "KFoldTempModel.h5"

      shutil.copyfile(temp_model_path,best_model_path)
      best_val_accuracy = kfold_val_accuracy
      if "accuracy" in h.history:
        best_train_accuracy = h.history["accuracy"][-1]
      elif "acc" in h.history:
        best_train_accuracy = h.history["acc"][-1]
      else:
        best_train_accuracy = "Unavailable"
    del net
    i += 1
    
          
  del X,Y
  print("Best validation accuracy: ", best_val_accuracy)
  print("Best training accuracy:", best_train_accuracy)
  print("Best fold:", best_fold)
  runtime = time.time() - start_time
  model = load_model(
    CHECKPOINT_DIR / "BestModel.h5",
    compile=False
  )
  
  print("Saved model to disk")
  with open(RESULTS_DIR / "metrics.txt", "w") as f:
    f.write(f"Runtime (hours): {runtime/3600:.2f}\n")
    f.write(f"Best Fold: {best_fold}\n")
    f.write(f"Best Training Accuracy: {best_train_accuracy}\n")
    f.write(f"Best Validation Accuracy: {best_val_accuracy}\n")
    f.write(f"Depth: {depth}\n")
    f.write(f"Epochs: {num_epochs}\n")
    f.write(f"K-Folds: {kf.get_n_splits()}\n")
    f.write(f"Depth: {depth}\n")
  return(model, h)
if __name__ == "__main__":
    train_ascon_distinguisher(10, depth=4)
