import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

# Setup MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Latihan_Salwa")

# Load data simpel
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2)

with mlflow.start_run():
    # Aktifkan autolog supaya otomatis tercatat
    mlflow.sklearn.autolog()

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    print("Model berhasil dilatih dan dicatat di MLflow!")