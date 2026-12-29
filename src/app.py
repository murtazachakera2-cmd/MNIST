## UNUSED FOR THE TIME BEING 
## reason: I learned javascript and turned it into a website
## because I wanted a website not a webapp


import numpy as np
from flask import Flask, request, jsonify, send_from_directory


SIZE = 28
CELL = 20

app = Flask(__name__)

def get_weights():
    weights = np.load("model_weights.npz")
    w1 = weights["w1"]
    b1 = weights["b1"]
    w2 = weights["w2"]
    b2 = weights["b2"]
    return w1, b1, w2, b2

def reLU(z):
    return np.maximum(0,z)

def softmax(z):
    z = z - z.max(axis=0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    w1, b1, w2, b2 = get_weights()
    pixels = np.array(request.json["Pixels"], dtype=float)
    z1 = w1 @ pixels + b1
    a1 = reLU(z1)
    z2 = w2 @ a1 + b2
    probs = softmax(z2).flatten()
    return jsonify({"digit": int(np.argmax(probs)), "probs":probs.tolist()})

if __name__ == "__main__":
    app.run(debug=True)