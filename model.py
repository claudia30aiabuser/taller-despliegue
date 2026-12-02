import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle 
import os

os.chdir(os.path.dirname(__file__)) # el puntero (=directorio actual de trabajo) tiene que apuntar al directorio 
                                    # aseguramos para estar tranquilos


# 111. load data
df = pd.read_csv('data/Advertising.csv', index_col=0) # para no usar esta columna durante entrenamiento
df.columns = [col.lower() for col in df.columns]

X = df.drop(columns=['sales'])
y = df['sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

numeric_features = ['tv', 'radio', 'newspaper']


# 222. process data
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer([          # esto que es ???????????
    ('num_processing', numeric_pipeline, numeric_features)
], verbose_feature_names_out = False)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])


# 333. cross_val (sin ajustar)
cross_val_train_MSE = cross_val_score(model, X_train, y_train, cv=4, scoring="neg_mean_squared_error")
cross_val_train_MAPE = cross_val_score(model, X_train, y_train, cv=4, scoring="neg_mean_absolute_percentage_error")

mse_cross_val = -np.mean(cross_val_train_MSE)
rmse_cross_val = np.mean([np.sqrt(-mse_fold) for mse_fold in cross_val_train_MSE])
mape_cross_val = -np.mean(cross_val_train_MAPE)


# 444. saco metricas de train
model.fit(X_train, y_train)

print("Train Mean Sales", y_train.mean())
print("MSE Cross: ", mse_cross_val)
print("RMSE Cross: ", rmse_cross_val)
print("MAPE Cross: ", mape_cross_val)
print("**********")
print("MSE Test: ", mean_squared_error(y_test, model.predict(X_test)))
print("RMSE Test: ", np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
print("MAPE Test: ", mean_absolute_percentage_error(y_test, model.predict(X_test)))

# 555. reentrenamos con TODOS los datos antes de guardar el modelo
model.fit(X, y)

with open('ad_model.pkl', 'wb') as f:
    pickle.dump(model, f)