import gc
import os
import pickle
from multiprocessing import Pool
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem import MolFromSmiles as smi2mol
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras import layers
RDLogger.DisableLog('rdApp.*')
np.set_printoptions(precision=3, suppress=True)
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

RADIUS = 2
BITS = 512
hidden_layers = 3
nodes = 256
learning_rate = 0.0005
reduction = 0.7274
dropout = 0.2577
BATCH_DIM = 1024
Num_features = 3
epochs = 500

mse = tf.keras.losses.MeanSquaredError()
def build_and_compile_model():
    layer_list = []
    for i in range(hidden_layers):
        num_nodes = int(round(nodes * reduction ** (i)))
        if num_nodes < 16:
            num_nodes = 16
        layer_list.extend([
            layers.Dense(num_nodes, activation='relu'),
            layers.Dropout(dropout, input_shape=(BATCH_DIM, num_nodes))
        ])
    model = keras.Sequential([
        *layer_list,
        layers.Dense(1)])
    loss = mse
    model.compile(loss=loss, optimizer=tf.keras.optimizers.Adam(learning_rate), metrics=[r2_score], run_eagerly=True)
    return model

smiles = pd.read_csv("./smiles.csv")
fingerprints = []
for i, row in smiles.iterrows():
    m1 = smi2mol(row["smiles"])
    fp = AllChem.GetMorganFingerprintAsBitVect(m1, RADIUS, nBits = BITS)
    fingerprints.append(np.array(fp))
df = pd.DataFrame(fingerprints)
df.to_csv('fingerprints.csv', index = False)
df1 = pd.read_csv("fingerprints.csv")
df2 = pd.read_csv("Normalized_features.csv")
df3 = pd.read_csv("solubilities.csv")
df = pd.concat([df1, df2, df3], axis = 1) 
train_df = df.sample(frac=0.8, random_state=42)
test_df = df.drop(train_df.index)
train_features = train_df.iloc[:, :BITS + Num_features]
test_features = test_df.iloc[:, :BITS + Num_features]
train_labels = train_df.iloc[:, -2:-1]
test_labels = test_df.iloc[:, -2:-1]

std_test = []
std_test_labels = np.std(test_labels) ** 2
std_test.append(std_test_labels)
np.savetxt('squared_std_test' + '.txt', std_test)
y_scaler = StandardScaler()
y_scaler.fit(train_labels)
Normalized_train_labels = pd.DataFrame(data=y_scaler.transform(train_labels))
Normalized_test_labels = pd.DataFrame(data=y_scaler.transform(test_labels))

train_x, train_y = train_features.values, Normalized_train_labels.values
test_x, test_y = test_features.values, Normalized_test_labels.values
def evaluate(dnn_model, test_x, test_y):
    preds = dnn_model.predict(test_x)
    r2 = []
    MSE = []
    r2.append(r2_score(test_y, preds))
    MSE.append(mse(test_y, preds))
    return np.array(r2), np.array(MSE)
callback = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=10)
dnn_model = build_and_compile_model()
dnn_model(train_x)
indices = np.arange(len(train_x))
results_train = []
results_valid = []
results_test = [] 
std_train = []
std_valid = []   
kf = KFold(n_splits=3)
for train_idx, valid_idx in kf.split(indices):
    dnn_model = build_and_compile_model()
    train_x_new = train_x[train_idx]
    train_y_new = train_y[train_idx]
    valid_x_new = train_x[valid_idx]
    valid_y_new = train_y[valid_idx]
    # For std only
    train_y_new_for_std = pd.DataFrame(train_y_new)
    valid_y_new_for_std = pd.DataFrame(valid_y_new)
    std_train_labels_squared = np.std(train_y_new_for_std) ** 2
    std_train.append(std_train_labels_squared)
    std_valid_labels_squared = np.std(valid_y_new_for_std) ** 2
    std_valid.append(std_valid_labels_squared)

    print('fitting model ...')
    history = dnn_model.fit(
        train_x_new, train_y_new,
        validation_data = (valid_x_new, valid_y_new),
        epochs=epochs,
        batch_size=BATCH_DIM,
        callbacks=[callback],
        verbose=True)

    print('evaluating ...')
    res_train = evaluate(dnn_model, train_x_new, train_y_new)
    results_train.append(res_train)
    res_valid = evaluate(dnn_model, valid_x_new, valid_y_new)
    results_valid.append(res_valid)
    res_test = evaluate(dnn_model, test_x, test_y)
    results_test.append(res_test)

results_train_mean = np.mean(results_train, axis=0)
results_valid_mean = np.mean(results_valid, axis=0)
results_test_mean = np.mean(results_test, axis=0)

results_train_std = np.std(results_train, axis=0)/np.sqrt(3)
results_valid_std = np.std(results_valid, axis=0)/np.sqrt(3)
results_test_std = np.std(results_test, axis=0)/np.sqrt(3)
    
std_train_mean = np.mean(std_train, axis=0)
std_valid_mean = np.mean(std_valid, axis=0)
    
print(f'R2 on train set: {results_train_mean[0]}+-{results_train_std[0]}, MSE on train set: {results_train_mean[1]}+-{results_train_std[1]}')
print(f'R2 on valid set: {results_valid_mean[0]}+-{results_valid_std[0]}, MSE on valid set: {results_valid_mean[1]}+-{results_valid_std[1]}')
print(f'R2 on test set: {results_test_mean[0]}+-{results_test_std[0]}, MSE on test set: {results_test_mean[1]}+-{results_test_std[1]}')
        
np.savetxt('train_mean' + '.txt', results_train_mean)
np.savetxt('train_std'  + '.txt', results_train_std)
np.savetxt('valid_mean' + '.txt', results_valid_mean)
np.savetxt('valid_std'  + '.txt', results_valid_std)
np.savetxt('test_mean'  + '.txt', results_test_mean)
np.savetxt('test_std'   + '.txt', results_test_std)
np.savetxt('squared_std_train_mean' + '.txt', std_train_mean)
np.savetxt('squared_std_valid_mean' + '.txt', std_valid_mean)

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.savefig('loss' + '.png')
plt.show()

plt.plot(history.history['r2_score'])
plt.plot(history.history['val_r2_score'])
plt.title('Model R2')
plt.ylabel('R2')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.savefig('R_2' + '.png')
plt.show()

