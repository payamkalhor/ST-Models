import os
import sys
import pandas as pd
from rdkit.Chem import MolFromSmiles as smi2mol
from rdkit.Chem import MolToSmiles as mol2smi
from rdkit.Chem import AllChem
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import cross_val_score,KFold, cross_validate
from sklearn.metrics import r2_score, mean_squared_error

BITS = 512
RADIUS = 2
Num_features = 18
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
std_train = []
std_valid = []
std_test_labels = np.std(test_labels) ** 2
std_test.append(std_test_labels)
train_std_1 = train_labels.sample(frac=0.8, random_state=42)
valid_std_1 = train_labels.drop(train_std_1.index)
train_std_2 = np.std(train_std_1) ** 2
valid_std_2 = np.std(valid_std_1) ** 2
std_train.append(train_std_2)
std_valid.append(valid_std_2)
np.savetxt('squared_std_test.txt', std_test)
np.savetxt('squared_std_train.txt', std_train)
np.savetxt('squared_std_valid.txt', std_valid)

y_scaler = StandardScaler()
y_scaler.fit(train_labels)
Normalized_train_labels = pd.DataFrame(data=y_scaler.transform(train_labels))
Normalized_test_labels = pd.DataFrame(data=y_scaler.transform(test_labels))
n_estimators = [int(x) for x in np.linspace(start = 100, stop = 1000, num = 50)] 
max_features = ['auto', 'sqrt', 'log2']
max_depth = [int(x) for x in np.linspace(10, 110, num = 10)] # or max_depth = list(range(10, 110)
max_depth.append(None)
min_samples_split = [2, 5, 10]
min_samples_leaf = [1, 2, 4] # or min_samples_leaf = list(range(1, 50))
bootstrap = [True, False]
random_grid = {'n_estimators': n_estimators,
               'max_features': max_features,
               'max_depth': max_depth,
               'min_samples_split': min_samples_split,
               'min_samples_leaf': min_samples_leaf,
               'bootstrap': bootstrap}
rf = RandomForestRegressor()
random_search = (RandomizedSearchCV(estimator = rf, param_distributions = random_grid, n_iter = 5, cv = 5, n_jobs = -1)).fit(train_features,
                                                                             Normalized_train_labels)
best_estimator = random_search.best_estimator_
cv_results = cross_validate(best_estimator, train_features, Normalized_train_labels, cv=3, scoring=('r2', 'neg_mean_squared_error'), return_train_score=True, return_estimator=True)
print(cv_results.keys())
for key in ['test', 'train']:
    print(key)
    print(f"Cross Validated {key} -MSE: average {cv_results[key+'_neg_mean_squared_error'].mean():.3f}, std {cv_results[key+'_neg_mean_squared_error'].std():.3f}")
    print(f"Cross Validated {key} R2: average {cv_results[key+'_r2'].mean():.3f}, std {cv_results[key+'_r2'].std():.3f}")
    print()
global_test_r2 = []
global_test_mse = []
for i in range(len(cv_results['estimator'])):
    global_test = (cv_results['estimator'][i].predict(test_features))
    global_test_mse.append(mean_squared_error(Normalized_test_labels, global_test))
    global_test_r2.append(r2_score(Normalized_test_labels, global_test))
global_test_mse_mean = np.mean(np.array(global_test_mse)) 
global_test_mse_std = np.std(np.array(global_test_mse))
global_test_r2_mean = np.mean(np.array(global_test_r2))  
global_test_r2_std = np.std(np.array(global_test_r2))
print()
print('global_test:')
print('global_test_mse_mean', global_test_mse_mean)
print('global_test_mse_std', global_test_mse_std)
print()
print('global_test_r2_mean', global_test_r2_mean)
print('global_test_r2_std', global_test_r2_std)

train_x, train_y = train_features.values, Normalized_train_labels.values
test_x, test_y = test_features.values, Normalized_test_labels.values


