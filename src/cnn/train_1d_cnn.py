import numpy as np
import pandas as pd
from pickle import dump
#from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint, LearningRateScheduler
from keras.models import Model, load_model
#from tensorflow.keras.optimizers import Adam
from keras.layers import Dropout, Dense, Conv1D, Input, Reshape, Permute, Add, Flatten, BatchNormalization, Activation
from keras import backend as K
import time
from keras.regularizers import l2

from sklearn.model_selection import KFold
import os
import shutil

from pathlib import Path

import tensorflow as tf

np.random.seed(42)
tf.random.set_seed(42)

bs = 5000;

# ===============================
# Dataset Configuration
# ===============================
DATASET = "1k"          # Options: 1k, 10k, 100k, 1M

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets for amrita paper" / "cc" / DATASET

# Temporary checkpoint directory
CHECKPOINT_DIR = BASE_DIR / "temp"
CHECKPOINT_DIR.mkdir(exist_ok=True)

wdir = str(CHECKPOINT_DIR) + "/"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)



def cyclic_lr(num_epochs, high_lr, low_lr):
  res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr);
  return(res);

def make_checkpoint(datei):
  res = ModelCheckpoint(datei, monitor='val_loss', save_best_only = True);
  return(res);

#make residual tower of convolutional blocks
def make_resnet(num_blocks=1, num_filters=32, num_outputs=1, d1=640, d2=640, word_size=320, ks=3,depth=10, reg_param=0.0001, final_activation='sigmoid'):
  #Input and preprocessing layers
  inp = Input(shape=(num_blocks * word_size * 2,));
  rs = Reshape((2 * num_blocks, word_size))(inp);
  perm = Permute((2,1))(rs);
  #add a single residual layer that will expand the data to num_filters channels
  #this is a bit-sliced layer
  conv0 = Conv1D(num_filters, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm);
  conv0 = BatchNormalization()(conv0);
  conv0 = Activation('relu')(conv0);
  #add residual blocks
  shortcut = conv0;
  for i in range(depth):
    conv1 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut);
    conv1 = BatchNormalization()(conv1);
    conv1 = Activation('relu')(conv1);
    conv2 = Conv1D(num_filters, kernel_size=ks, padding='same',kernel_regularizer=l2(reg_param))(conv1);
    conv2 = BatchNormalization()(conv2);
    conv2 = Activation('relu')(conv2);
    shortcut = Add()([shortcut, conv2]);
    
    
  #add prediction head
  flat1 = Flatten()(shortcut);
  dense1 = Dense(d1,kernel_regularizer=l2(reg_param))(flat1);#output array of shape d1and regularizer
  dense1 = BatchNormalization()(dense1);
  dense1 = Activation('relu')(dense1);
  #dense1 = Dropout(0.5)(dense1)
  dense2 = Dense(d1, kernel_regularizer=l2(reg_param))(dense1);  # output array of shape d1and regularizer
  dense2 = BatchNormalization()(dense2);
  dense2 = Activation('relu')(dense2);
  dense3 = Dense(d1, kernel_regularizer=l2(reg_param))(dense2);  # output array of shape d1and regularizer
  dense3 = BatchNormalization()(dense3);
  dense3 = Activation('relu')(dense3);
  #dense2 = Dropout(0.5)(dense2)
  out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense3);
  model = Model(inputs=inp, outputs=out);#creates model using the specified inputs and output layer
  
  return(model);

def train_ascon_distinguisher(num_epochs, num_rounds=7, depth=3):
  start_time = time.time()
  #train and evaluate
  print(f"Using dataset: {DATASET}")
  print(f"Dataset path: {DATASET_DIR}")

  if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")
  
  X = pd.read_csv(DATASET_DIR / "CCdataset-new-4.csv",header=None,dtype=str)
  Y = pd.read_csv(DATASET_DIR / "CClabel-new-4.csv",header=None)
  print("Raw X shape:", X.shape)
  print("Raw Y shape:", Y.shape)
  print("First sample length:", len(X.iloc[0, 0]))
  print("First 20 bits:", X.iloc[0, 0][:20])
  if X.shape[1] == 1:
    # One column containing a 640-bit string
    X = np.array([[int(bit) for bit in row] for row in X[0]], dtype=np.uint8)
  else:
    # Already stored as 640 columns
    X = X.astype(np.uint8).to_numpy()
  Y = np.array(Y, dtype=np.uint8).reshape(-1, 1)
  print("Converted X shape:", X.shape)
  print("Converted Y shape:", Y.shape)
  print("First 20 converted bits:", X[0][:20])
  print("X dtype:", X.dtype)
  print("X Shape : ",X.shape)
  print("Y Shape : ",Y.shape)
  print("Unique labels:", np.unique(Y))
  print("Zeros:", np.sum(Y == 0))
  print("Ones :", np.sum(Y == 1))

  kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
  )
  
  best_val_accuracy = -float("inf")
  best_train_accuracy = 0
  best_fold = 0
  i=1
  for train_index, test_index in kf.split(X):
    print("Fitting the model on Fold : ",i)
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

    h = net.fit(X_train, Y_train, epochs=num_epochs, batch_size=bs, callbacks=[lr, check], verbose=1, validation_data=(X_test, Y_test))
    print(h.history.keys())
    print("======="*12, end="\n\n\n")
    # obtain validation accuracy for this fold (support both keras key names)
    if 'val_accuracy' in h.history:
      kfold_val_accuracy = h.history['val_accuracy'][-1]
    elif 'val_acc' in h.history:
      kfold_val_accuracy = h.history['val_acc'][-1]
    else:
      kfold_val_accuracy = None

    if kfold_val_accuracy is not None and best_val_accuracy < kfold_val_accuracy:
      best_model_path = CHECKPOINT_DIR / "BestModel.h5"
      temp_model_path = CHECKPOINT_DIR / "KFoldTempModel.h5"
      shutil.copyfile(temp_model_path, best_model_path)

      best_val_accuracy = kfold_val_accuracy
      best_fold = i

      if "accuracy" in h.history:
          best_train_accuracy = h.history["accuracy"][-1]
      elif "acc" in h.history:
          best_train_accuracy = h.history["acc"][-1]
    
    del net
    i+=1
          
  del X,Y
  print("Best validation accuracy: ", best_val_accuracy)
  print("Best training accuracy:", best_train_accuracy)
  print("Best fold:", best_fold)
  runtime = time.time() - start_time
  

  with open(RESULTS_DIR / "metrics.txt", "w") as f:
    f.write(f"Runtime (hours): {runtime/3600:.2f}\n")
    f.write(f"Best Training Accuracy: {best_train_accuracy}\n")
    f.write(f"Best Validation Accuracy: {best_val_accuracy}\n")
    f.write(f"Best Fold: {best_fold}\n")
    if "accuracy" in h.history:
        f.write(f"Final Training Accuracy: {h.history['accuracy'][-1]}\n")
    elif "acc" in h.history:
        f.write(f"Final Training Accuracy: {h.history['acc'][-1]}\n")

    if "val_accuracy" in h.history:
        f.write(f"Final Validation Accuracy: {h.history['val_accuracy'][-1]}\n")
    elif "val_acc" in h.history:
        f.write(f"Final Validation Accuracy: {h.history['val_acc'][-1]}\n")

    f.write(f"Training Loss: {h.history['loss'][-1]}\n")
    f.write(f"Validation Loss: {h.history['val_loss'][-1]}\n")
  # return best model path (if saved) and last history
  best_model_path = CHECKPOINT_DIR / "BestModel.h5"
  if best_model_path.exists():
    return(str(best_model_path), h)
  return(None, h)

if __name__ == "__main__":
    train_ascon_distinguisher(5)
    print(f"\nMetrics saved to: {RESULTS_DIR / 'metrics.txt'}")
