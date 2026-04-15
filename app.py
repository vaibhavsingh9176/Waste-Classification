import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

# Load your trained model (update path if needed)
model = tf.keras.models.load_model("model.h5")

labels = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

def predict(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    idx = np.argmax(pred)
    confidence = np.max(pred)

    label = labels[idx]

    suggestions = {
        "plastic": "Rinse and recycle",
        "glass": "Clean and place in glass bin",
        "metal": "Remove residue and recycle",
        "paper": "Keep dry and recycle",
        "cardboard": "Flatten and recycle",
        "trash": "Dispose in general waste"
    }

    return f"{label} ({confidence*100:.2f}%)", suggestions[label]

app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=["text", "text"],
    title="AI-Based Smart Waste Classification System",
    description="Upload an image to classify waste and get disposal suggestion"
)

app.launch()