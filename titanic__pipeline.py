import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, r2_score

df=pd.read_csv('train.csv')
df.drop(columns=['PassengerId','Name','Ticket','Cabin'],inplace=True)

# importing dataset 
# Applying TrainTestSplit
X_train, X_test, y_train, y_test = train_test_split(df.drop(columns=['Survived']), df['Survived'], random_state=42, test_size= 0.2)

# Applying ColumnTransformer for easy data preprocessing
trf1 = ColumnTransformer([
    ('impute_age',SimpleImputer(strategy='median'),[2]),
    ('impute_embarked',SimpleImputer(strategy='most_frequent'),[6])
],remainder='passthrough')

trf2= ColumnTransformer([
    ('ohe_sex_embarked',OneHotEncoder(drop='first',sparse_output=False,handle_unknown='ignore'),[1,6])
],remainder='passthrough')

trf3= ColumnTransformer([
    ('Scale',StandardScaler(),slice(0,8))
])
# Training the model
trf4 = LogisticRegression()
# Creating the Pipeline 
pipe = Pipeline([   
    ('trf1',trf1),
    ('trf2',trf2),
    ('trf3',trf3),
    ('trf4',trf4)
])

# Fitting it with x_train, y_train
pipe.fit(X_train,y_train)

y_pred = pipe.predict(X_test)
print(accuracy_score(y_test,y_pred))

# Using Grid search CV
 
param_grid = {
    'trf4__C': [0.1,1,10,100],
    'trf4__penalty':['l1','l2'],
    'trf4__solver': ['liblinear','saga'],
    'trf4__max_iter':[200,500,1000]
}

gs = GridSearchCV(
    estimator = pipe,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=1,
    
)

gs.fit(X_train,y_train)

print("Best Parameters",gs.best_params_)
print("Best Scores",gs.best_score_)

Best_Model = gs.best_estimator_
final_pred = Best_Model.predict(X_test)

print("Final Accuracy Score After Tuning: ",accuracy_score(final_pred,y_test))