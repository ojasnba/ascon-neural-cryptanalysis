#import hight as sp
import numpy as np
import pandas as pd
from sklearn import metrics

from keras.models import model_from_json
"""
#load distinguishers
json_file = open('single_block_resnet.json','r');
json_model = json_file.read();

net5 = model_from_json(json_model);
net6 = model_from_json(json_model);
net7 = model_from_json(json_model);
net8 = model_from_json(json_model);

net5.load_weights('net5_small.h5');
net6.load_weights('net6_small.h5');
net7.load_weights('net7_small.h5');
net8.load_weights('net8_small.h5');
"""

def evaluate():

    X = pd.read_csv("datasets/cc/1M/CCdataset-new-4.csv",header=None,dtype=str)
    Y = pd.read_csv("datasets/cc/1M/CClabel-new-4.csv",header=None)
    #P=pd.read_csv("/content/PP-set-for-CC.csv",header=None)
    X = np.array(
    [[int(bit) for bit in sample] for sample in X.iloc[:, 0]],
    dtype=np.uint8
    )
    Y = np.array(Y, dtype=np.uint8).reshape(-1, 1)

    print("X shape:", X.shape)
    print("Y shape:", Y.shape)

    json_file = open("models/1dcnn/1m/model_ascon_PC-3-1dcnn.json", "r")
    loaded_model_json = json_file.read()
    json_file.close()
    net = model_from_json(loaded_model_json)
    # load weights into new model
    net.load_weights("models/1dcnn/1m/model_ascon_PC-3-1dcnn.weights.h5")
    print("Loaded model from disk")

    # predicted_probs = []
    # true_classes =  [Y]

    # for images, labels in X:
    #     predicted_probs = np.concatenate([predicted_probs,model(X)])
    # true_classes = np.concatenate([true_classes, labels.numpy()])
    Z = net.predict(X, batch_size=1024, verbose=1);
    #Zbin = Zbin.reshape(1,10)
    print("First 10 probabilities:", Z[:10].flatten())

    Z1 = (Z < 0.5).astype(int).flatten()

    Y1 = Y.flatten()

    print("First 10 predictions:", Z1[:10])
    print("First 10 labels:", Y1[:10])
    print("Y dtype:", Y1.dtype)
    #Zbin = (Z > 0.5)
    print(metrics.confusion_matrix(Y1, Z1, labels=[0, 1]))
    print(metrics.classification_report(Y1, Z1, labels=[0, 1]))
    """
    index=[]
    for i in range(len(Y1)):
      if Y1[i]==Z1[i] and Z[i]>=0.9:
        #print("Y=",Y1[i],",Z=",Z1[i])
        index.append(i)
        #samples=X.loc[i,:]
        #print(str(sample))
    samples=X.loc[index,:]
    pt=P.loc[index,:]
    #print(samples)
    samples.to_csv('sample-with-0.9-above-pred-asconhight.csv', header=False, index=False)
    pt.to_csv('pt-of-0.9.csv',header=False, index=False)
    index=[]
    for i in range(len(Y1)):
      if Y1[i]==Z1[i] and Z[i]<=0.1:
        #print("Y=",Y1[i],",Z=",Z1[i])
        index.append(i)
        #samples=X.loc[i,:]
        #print(str(sample))
    samples=X.loc[index,:]
    pt=P.loc[index,:]
    print(samples)
    samples.to_csv('sample-with-0.1-below-pred-asconhight.csv', header=False, index=False)
    pt.to_csv('pt-of-0.1.csv',header=False, index=False)
    """
evaluate()