from pathlib import Path

import numpy as np
import pandas as pd
from pickle import dump
import os
  

from keras.callbacks import ModelCheckpoint, LearningRateScheduler
from keras.models import Model, load_model
from keras.layers import Input, LSTM, Dense, Dropout

from sklearn.model_selection import KFold
import os
os.makedirs("models/rnn/lstm/1m", exist_ok=True)
import shutil



BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "cc" / "10k"

bs = 1024;
wdir = './freshly_trained_nets/'
os.makedirs(wdir, exist_ok=True)

def cyclic_lr(num_epochs, high_lr, low_lr):
  res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr);
  return(res);

def make_checkpoint(datei):
  res = ModelCheckpoint(datei, monitor='val_loss', save_best_only = True);
  return(res);

def make_lstm(hidden_units1=128, hidden_units2=64):

   inp = Input(shape=(640, 1))

   x = LSTM(hidden_units1, return_sequences=True)(inp)
   x = Dropout(0.3)(x)

   x = LSTM(hidden_units2)(x)
   x = Dropout(0.3)(x)

   x = Dense(64, activation="relu")(x)

   out = Dense(1, activation="sigmoid")(x)

   model = Model(inputs=inp, outputs=out)

   return model


def train_ascon_distinguisher(num_epochs, num_rounds=7, depth=3):
  #train and evaluate
  X = pd.read_csv(DATASET_DIR / "CCdataset-new-4.csv", header=None, dtype=str)
  Y = pd.read_csv(DATASET_DIR / "CClabel-new-4.csv", header=None) 
  print("Raw X shape:", X.shape)
  print("Raw Y shape:", Y.shape)
  print("First sample length:", len(X.iloc[0, 0]))
  print("First 20 bits:", X.iloc[0, 0][:20])
  X = np.array([[int(bit) for bit in row] for row in X[0]],dtype=np.uint8)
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
    net = make_lstm()
    net.compile(optimizer='adam',loss='mse',metrics=['acc'])
    #create learnrate schedule
    lr = LearningRateScheduler(cyclic_lr(10,0.002, 0.0001))
    #set up model checkpoint
    check = make_checkpoint(wdir+'KFoldTempModel.h5')
    
    h = net.fit(X_train, Y_train, epochs=num_epochs, batch_size=bs,callbacks=[lr,check] , verbose=1, validation_data=(X_test, Y_test))
    print(h.history.keys())
    print("======="*12, end="\n\n\n")
    if "val_accuracy" in h.history:
        kfold_val_accuracy = np.max(h.history["val_accuracy"])
    else:
        kfold_val_accuracy = np.max(h.history["val_acc"])
    if best_val_accuracy<kfold_val_accuracy:
      shutil.copyfile(wdir+'KFoldTempModel.h5', wdir+'BestModel.h5')
      best_val_accuracy=kfold_val_accuracy
    
    del net
    i+=1
          
  del X,Y
  print("Best validation accuracy: ", best_val_accuracy)
  
  model = load_model(wdir+'BestModel.h5', compile=False)
  model_json = model.to_json()
  with open("models/rnn/lstm/1m/model_ascon_lstm.json", "w") as json_file:
      json_file.write(model_json)
  # serialize weights to HDF5
  model.save_weights("models/rnn/lstm/1m/model_ascon_lstm.weights.h5")
  print("Saved model to disk")
  with open("models/rnn/lstm/1m/metrics.txt", "w") as f:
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
  return(model, h)

train_ascon_distinguisher(5)
