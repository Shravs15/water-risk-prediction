from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    with open("accuracy.txt", "r") as f:
        accuracy = f.read()
    return render_template("index.html", accuracy=accuracy)

@app.route("/predict", methods=["POST"])
def predict():
    # Get form values
    ph = float(request.form["ph"])
    hardness = float(request.form["Hardness"])
    solids = float(request.form["Solids"])
    chloramines = float(request.form["Chloramines"])
    sulfate = float(request.form["Sulfate"])
    conductivity = float(request.form["Conductivity"])
    organic_carbon = float(request.form["Organic_carbon"])
    trihalomethanes = float(request.form["Trihalomethanes"])
    turbidity = float(request.form["Turbidity"])

    features = np.array([[ph, hardness, solids, chloramines,
                          sulfate, conductivity, organic_carbon,
                          trihalomethanes, turbidity]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "Low Risk (Safe Water)"
    else:
        result = "High Risk (Unsafe Water)"

    return render_template("index.html",
                       prediction_text=result,
                       accuracy=open("accuracy.txt").read())

if __name__ == "__main__":
    app.run(debug=True)