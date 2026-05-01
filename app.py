from flask import Flask, render_template, request
import os
import torch
from src.model import get_resnet18
from src.predict import predict_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load ResNet model
model = get_resnet18()
model.load_state_dict(torch.load("forgery_model.pth", map_location="cpu"))
model.eval()

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]
        if file.filename:
            image_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(image_path)

            result, confidence = predict_image(model, image_path)

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image=image_path
    )

if __name__ == "__main__":
    app.run(debug=True)
