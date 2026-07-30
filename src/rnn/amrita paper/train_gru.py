from pathlib import Path

import numpy as np
import pandas as pd
from pickle import dump
import os

from keras.layers import GRU, LSTM
  

from keras.callbacks import ModelCheckpoint, LearningRateScheduler
from keras.models import Model, load_model

from keras.layers import (
    Input,
    GRU,
    LSTM,
    Dense,
    Dropout
)

from sklearn.model_selection import KFold
import os
import shutil

import tensorflow as tf

np.random.seed(42)
tf.random.set_seed(42)

# ===============================
# Model Configuration
# ===============================
MODEL_TYPE = "gru"      # Options: "gru", "lstm"

DATASET= "1k"           # Options: "1k","10k","100k","1M"

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = (BASE_DIR /"datasets for amrita paper" /"cc" /DATASET)

CHECKPOINT_DIR = BASE_DIR / "temp"
CHECKPOINT_DIR.mkdir(exist_ok=True)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

bs = 1024;

def cyclic_lr(num_epochs, high_lr, low_lr):
  res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr);
  return(res);

def make_checkpoint(datei):
  res = ModelCheckpoint(datei, monitor='val_loss', save_best_only = True);
  return(res);

def make_rnn(model_type="gru",
             hidden_units1=128,
             hidden_units2=64):

    inp = Input(shape=(640,1))

    if model_type.lower() == "gru":

        x = GRU(hidden_units1,
                return_sequences=True)(inp)

        x = Dropout(0.3)(x)

        x = GRU(hidden_units2)(x)

    elif model_type.lower() == "lstm":

        x = LSTM(hidden_units1,
                 return_sequences=True)(inp)

        x = Dropout(0.3)(x)

        x = LSTM(hidden_units2)(x)

    else:
        raise ValueError(
            "model_type must be 'gru' or 'lstm'"
        )

    x = Dropout(0.3)(x)

    x = Dense(64,
              activation="relu")(x)

    out = Dense(
        1,
        activation="sigmoid"
    )(x)

    return Model(inp, out)


def train_ascon_distinguisher(num_epochs):
  #train and evaluate
  X = pd.read_csv(DATASET_DIR / "CCdataset-new-4.csv", header=None, dtype=str)
  Y = pd.read_csv(DATASET_DIR / "CClabel-new-4.csv", header=None) 
  print("Raw X shape:", X.shape)
  print("Raw Y shape:", Y.shape)
  print("First sample length:", len(X.iloc[0, 0]))
  print("First 20 bits:", X.iloc[0, 0][:20])
  if X.shape[1] == 1:
    X = np.array(
        [[int(bit) for bit in row] for row in X.iloc[:, 0]],
        dtype=np.uint8
    )
  else:
    X = X.astype(np.uint8).to_numpy()
  Y = np.array(Y, dtype=np.uint8).reshape(-1, 1)
  print("Converted X shape:", X.shape)
  print("Converted Y shape:", Y.shape)
  X = X.reshape(-1, 640, 1)
  print("GRU input shape:", X.shape)
  print("First 20 converted bits:", X[0][:20].flatten())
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
  
  best_val_accuracy=0
  i=1
  for train_index, test_index in kf.split(X):
    print("Fitting the model on Fold : ",i)
    X_train, X_test = X[train_index], X[test_index]
    Y_train, Y_test = Y[train_index], Y[test_index]

    #create the network
    net = make_rnn(MODEL_TYPE)
    net.compile(optimizer='adam',loss='mse',metrics=['acc'])
    #create learnrate schedule
    lr = LearningRateScheduler(cyclic_lr(10,0.002, 0.0001))
    #set up model checkpoint
    ckpt_path = CHECKPOINT_DIR / "KFoldTempModel.h5"
    check = make_checkpoint(str(ckpt_path))
    h = net.fit(X_train, Y_train, epochs=num_epochs, batch_size=bs,callbacks=[lr,check] , verbose=1, validation_data=(X_test, Y_test))
    print(h.history.keys())
    print("======="*12, end="\n\n\n")
    if "val_accuracy" in h.history:
        kfold_val_accuracy = np.max(h.history["val_accuracy"])
    else:
        kfold_val_accuracy = np.max(h.history["val_acc"])
    if best_val_accuracy<kfold_val_accuracy:
      best_model_path = CHECKPOINT_DIR / f"BestModel_{MODEL_TYPE}.h5"
      temp_model_path = CHECKPOINT_DIR / "KFoldTempModel.h5"

      shutil.copyfile(temp_model_path,best_model_path)
      best_val_accuracy=kfold_val_accuracy
    
    del net
    i+=1
  
  del X,Y
  print("Best validation accuracy: ", best_val_accuracy)
  
  best_model_path = CHECKPOINT_DIR / f"BestModel_{MODEL_TYPE}.h5"
  print("Saved model to disk")
  with open(RESULTS_DIR / f"{MODEL_TYPE}_metrics.txt", "w") as f:

    f.write(f"Model: {MODEL_TYPE.upper()}\n")
    f.write(f"Best Validation Accuracy: {best_val_accuracy}\n")

    f.write(f"Best Validation Accuracy: {best_val_accuracy}\n")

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
    if best_model_path.exists():
        return str(best_model_path), h

    return None, h

if __name__ == "__main__":
    train_ascon_distinguisher(5)

    print(
        f"\nMetrics saved to: "
        f"{RESULTS_DIR / f'{MODEL_TYPE}_metrics.txt'}"
    )