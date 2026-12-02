from fastapi import FastAPI
import os
import pickle
import pandas as pd
# sklearn aqui ni hace falta si no reentrenasemos con datos nuevos
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import numpy as np
# NO estamos trayendo los modelos !!!! ya esta su pipeline en pickle
# Ctrl+C = matar el proceso en Bash
from typing import Annotated
from fastapi import Body
from pydantic import BaseModel, ConfigDict, Field

os.chdir(os.path.dirname(__file__))

# 1. instanciamos un objeto en la variable
app = FastAPI()  


# 2. Carga el modelo
with open("ad_model.pkl", "rb") as f:
    model=pickle.load(f)


# 3. Enruta la landing page (endpoint /)
@app.get("/")
def hello():      # Ligado al endpoint "/" o sea el home, con el método GET
    return "Bienvenido a mi API del modelo advertising"


# 4. Enruta la funcion al endpoint /api/v1/predict
@app.get("/api/v1/predict")
def predict(tv: float | None = None, radio: float | None = None, newspaper: float | None = None): 
# Ligado al endpoint '/api/v1/predict', con el método GET
    values = {'tv': tv, 'radio': radio, 'newspaper': newspaper}
    # la lista para los None:
    missing = [name for name, val in values.items() if val is None]
    # se pasan los valores de dicc de input al formato de DF (asi entrenabamos al modelo)
    input_data = pd.DataFrame({name: [np.nan if val is None else val] for name, val in values.items()})
    prediction = model.predict(input_data)
    # la prediccion es una Series de 1 solo valor
    response = {'predictions': float(prediction[0])}
    if missing:
        response['warning'] = f"Missing values imputed for: {', '.join(missing)}"

    return response


# 5. Enruta la funcion al endpoint /api/v1/retrain
@app.get("/api/v1/retrain")
def retrain(): # normalmente esto NO existe como un endpoint
    global model
    # modelo del marco global ????????????
    if os.path.exists("data/Advertising_new.csv"):
        data = pd.read_csv('data/Advertising_new.csv')
        data.columns = [col.lower() for col in data.columns]

        X = data.drop(columns=['sales'])
        y = data['sales']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

        model.fit(X_train, y_train)
        rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
        mape = mean_absolute_percentage_error(y_test, model.predict(X_test))
        model.fit(X, y)

        with open('ad_model.pkl', 'wb') as f:
            pickle.dump(model, f)

        return {'message': f"Model retrained. New evaluation metric RMSE: {rmse}, MAPE: {mape}"}
    else:
        return {'message': "New data for retrain NOT FOUND. Nothing done!"}

    
# (Extra, apartado #4) Modelos Pydantic y endpoint POST /api/v2/predict

class AdInput(BaseModel):
    """Inversión en publicidad de un anuncio, en miles de dólares."""
    model_config = ConfigDict(extra='forbid')  # un campo desconocido es un error
    
    # aqui controlamos que no pasen numeros negativos en la peticion
    tv: float | None = Field(default=None, ge=0, description='Inversión en TV (miles de $)', examples=[230.1])
    radio: float | None = Field(default=None, ge=0, description='Inversión en radio (miles de $)', examples=[37.8])
    newspaper: float | None = Field(default=None, ge=0, description='Inversión en prensa (miles de $)', examples=[69.2])


class PredictionOut(BaseModel):
    prediction: float = Field(description='Ventas esperadas (unidades)')
    imputed: list[str] = Field(description='Campos que faltaban y ha imputado el modelo')

# soooolo desde version 2 (v2)
# aqui ya podemos mandar a predecir DF con 1000 filas
@app.post('/api/v2/predict', response_model=list[PredictionOut])
def predict_v2(items: Annotated[list[AdInput], Body(min_length=1, max_length=1000)]):
    rows = [item.model_dump() for item in items]
    input_data = pd.DataFrame(rows, columns=['tv', 'radio', 'newspaper'], dtype=float)  # None -> NaN
    predictions = model.predict(input_data)

    return [
        PredictionOut(prediction=float(pred), imputed=[name for name, val in row.items() if val is None])
        for row, pred in zip(rows, predictions)
    ]

# No hay app.run(): la API se arranca desde un terminal, en esta carpeta, con
#     fastapi dev app_model.py
