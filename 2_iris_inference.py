"""Predict with the registered model. Usage: python 2_iris_inference.py [sepal_len sepal_wid petal_len petal_wid]"""
import sys

import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5000")  # needs `mlflow ui`/server running
NAMES = ["setosa", "versicolor", "virginica"]
COLS = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]


def main() -> None:
    row = [float(a) for a in sys.argv[1:5]] if len(sys.argv) >= 5 else [5.1, 3.5, 1.4, 0.2]
    model = mlflow.pyfunc.load_model("models:/test/1")
    pred = int(model.predict(pd.DataFrame([row], columns=COLS))[0])
    print(f"{row} -> {NAMES[pred]}")


if __name__ == "__main__":
    main()
