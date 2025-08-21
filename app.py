from flask import Flask, request, render_template, send_file
from ultralytics import YOLO
import numpy as np
import cv2
import io
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "runs", "best.pt")

try:
    model = YOLO(MODEL_PATH)
    print(f"[INFO] YOLOv8 model loaded successfully from: {MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Failed to load YOLOv8 model: {e}")
    model = None
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Model not loaded. Check the server logs for errors.", 500

    if 'image' not in request.files:
        return "No image file found in the request.", 400

    image_file = request.files['image']
    if image_file.filename == '':
        return "No file selected.", 400

    try:
        image_bytes = image_file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_np is None:
            return "Invalid image format. Could not decode.", 400

        results = model.predict(img_np, conf=0.25)
        annotated_img = results[0].plot()

        _, buffer = cv2.imencode('.jpg', annotated_img)
        img_io = io.BytesIO(buffer)
        img_io.seek(0)

        return send_file(img_io, mimetype='image/jpeg')

    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return f"An internal error occurred: {str(e)}", 500

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
