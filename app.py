from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load best model + vectorizer
model = pickle.load(open("best_model.pkl", "rb"))
cv = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    skills = request.form["skills"]

    # Convert input to numerical
    data = cv.transform([skills])

    # Predict
    result = model.predict(data)[0]

    return render_template("result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)