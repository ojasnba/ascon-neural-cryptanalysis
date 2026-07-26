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

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets" / "cc" / "1M"


from sklearn.model_selection import KFold
import os
os.makedirs("models/1dcnn/1m", exist_ok=True)
import shutil

bs = 5000;
wdir = './freshly_trained_nets/'
os.makedirs(wdir, exist_ok=True)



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
  print("First 20 converted bits:", X[0][:20])
  print("X dtype:", X.dtype)
  print("X Shape : ",X.shape)
  print("Y Shape : ",Y.shape)
  print("Unique labels:", np.unique(Y))
  print("Zeros:", np.sum(Y == 0))
  print("Ones :", np.sum(Y == 1))

  kf = KFold(n_splits=3)
  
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
    check = make_checkpoint(wdir+'KFoldTempModel.h5')
    
    h = net.fit(X_train, Y_train, epochs=num_epochs, batch_size=bs,callbacks=[lr,check] , verbose=1, validation_data=(X_test, Y_test))
    print(h.history.keys())
    print("======="*12, end="\n\n\n")

    # ----------------------------------------------------------------
    # NEW CODE: Save fold history to CSV
    # ----------------------------------------------------------------
    # Dynamically find keys to support both legacy and newer TF variations
    train_acc_key = 'accuracy' if 'accuracy' in h.history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in h.history else 'val_acc'
    
    # Track epoch numbers starting at 1
    epochs_list = list(range(1, len(h.history['loss']) + 1))
    
    # Structure dataframe per requirements
    history_df = pd.DataFrame({
        'Epoch': epochs_list,
        'Training Accuracy': h.history[train_acc_key],
        'Validation Accuracy': h.history[val_acc_key],
        'Training Loss': h.history['loss'],
        'Validation Loss': h.history['val_loss']
    })
    
    # Save target CSV mapping to current fold
    history_df.to_csv(f"fold{i}_history.csv", index=False)
    # ----------------------------------------------------------------

    # obtain validation accuracy for this fold (support both keras key names)
    if 'val_accuracy' in h.history:
      kfold_val_accuracy = h.history['val_accuracy'][-1]
    elif 'val_acc' in h.history:
      kfold_val_accuracy = h.history['val_acc'][-1]
    else:
      kfold_val_accuracy = None

    if kfold_val_accuracy is not None and best_val_accuracy < kfold_val_accuracy:
      shutil.copyfile(
          wdir + 'KFoldTempModel.h5',
          wdir + 'BestModel.h5'
      )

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
  
  model = load_model(wdir+'BestModel.h5', compile=False)
  model_json = model.to_json()
  with open(
    "models/1dcnn/1m/model_ascon_PC-3-1dcnn.json","w")as json_file:
      json_file.write(model_json)
  # serialize weights to HDF5
  model.save_weights("models/1dcnn/1m/model_ascon_PC-3-1dcnn.weights.h5")
  print("Saved model to disk")
  with open("models/1dcnn/1m/metrics.txt", "w") as f:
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
  return(model, h)

train_ascon_distinguisher(10)