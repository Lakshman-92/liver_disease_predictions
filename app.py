from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("../model/liver_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=['POST'])
def predict():
    data = [
        float(request.form['age']),
        int(request.form['gender']),
        float(request.form['total_bilirubin']),
        float(request.form['direct_bilirubin']),
        float(request.form['alk_phos']),
        float(request.form['alanine']),
        float(request.form['aspartate']),
        float(request.form['proteins']),
        float(request.form['albumin']),
        float(request.form['ag_ratio'])
    ]

    final_input = np.array(data).reshape(1, -1)
    output = model.predict(final_input)[0]

    result = "Liver Disease Detected" if output == 1 else "No Liver Disease"
    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
