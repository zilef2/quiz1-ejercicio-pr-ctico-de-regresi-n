import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing
import os
import shutil

import numpy as np

class PerceptronRegresion:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.epochs = iterations
        self.weights = None
        self.bias = 0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # 1. Inicialización de parámetros
        self.weights = np.zeros(n_features)
        
        for _ in range(self.epochs):
            # 2. Forward Pass: Predicción lineal
            y_pred = np.dot(X, self.weights) + self.bias
            
            # 3. Cálculo del Error (MSE - Mean Squared Error)
            # 4. Backward Pass: Cálculo de gradientes
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # 5. Actualización de pesos (Descenso de Gradiente)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    

# Opción A: Intentar descargar de nuevo ignorando el error
try:
    data = fetch_california_housing(download_if_missing=True)
except Exception as e:
    print(f"Error detectado: {e}")
    print("Intentando limpiar caché de Scikit-Learn...")
    
    # Opción B: Borrar la carpeta de datos corruptos manualmente
    # Scikit-learn guarda los datos en ~/scikit_learn_data
    user_home = os.path.expanduser('~')
    scikit_data_path = os.path.join(user_home, 'scikit_learn_data')
    
    if os.path.exists(scikit_data_path):
        shutil.rmtree(scikit_data_path)
        print("Caché eliminado. Reintentando descarga...")
        data = fetch_california_housing(download_if_missing=True)
    
X = data.data
y = data.target
print(f"Dataset cargado: {X.shape[0]} filas y {X.shape[1]} columnas.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"X_train: {X_train.shape}")
print(f"y_train: {y_train.shape}")
print(f"X_test: {X_test.shape}")
print(f"y_test: {y_test.shape}")


modelo = PerceptronRegresion(learning_rate=0.01, iterations=2000)

print("Entrenando...")
modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)

# Cálculo del error final en el set de prueba
mse_final = np.mean((y_test - predicciones)**2)
print(f"El error cuadrático medio (MSE) final es: {mse_final:.4f}")

# Ejemplo de predicción vs realidad
print(f"Predicción: {predicciones[0]:.2f} | Valor Real: {y_test[0]:.2f}")

# Realizar una predicción
prediccion_normalizada = modelo.predict(X_test[0])

# Convertir a valor monetario real
valor_real_dolares = y_test[0] * 100000
valor_predicho_dolares = prediccion_normalizada * 100000

print(f"Valor Real: ${valor_real_dolares:,.2f}")
print(f"Valor Predicho por el Perceptrón: ${valor_predicho_dolares:,.2f}")

# Los resultados fueron:
# El error cuadrático medio (MSE) final es: 0.5546
# Predicción: 0.80 | Valor Real: 0.48
# Valor Real: $47,700.00
# Valor Predicho por el Perceptrón: $79,799.33