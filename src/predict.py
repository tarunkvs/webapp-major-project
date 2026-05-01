import cv2
import torch
import matplotlib.pyplot as plt
import os

def predict_image(model, image_path):
    model.eval()

    # ---------------------------
    # Load & preprocess image
    # ---------------------------
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float()

    with torch.no_grad():
        output = model(img)

        # ✅ Correct for 2-class model
        probs = torch.softmax(output, dim=1)
        prob_forged = probs[0][1].item()   # class 1 = FORGED

    # ---------------------------
    # Threshold-based decision
    # ---------------------------
    THRESHOLD = 0.6  # safer threshold

    if prob_forged >= THRESHOLD:
        label = "FORGED"
        confidence = prob_forged * 100
    else:
        label = "ORIGINAL"
        confidence = (1 - prob_forged) * 100

    # Clamp confidence (avoid fake 99–100%)
    confidence = min(confidence, 95.0)

    # ---------------------------
    # Save result image
    # ---------------------------
    os.makedirs("static/results", exist_ok=True)
    save_path = "static/results/prediction.png"

    plt.imshow(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB))
    plt.title(f"{label} ({confidence:.2f}%)")
    plt.axis("off")
    plt.savefig(save_path)
    plt.close()

    return label, confidence