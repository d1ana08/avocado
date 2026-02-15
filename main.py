from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn

avocado_app = FastAPI()

model = joblib.load("log_model.pkl")
scaler = joblib.load("scaler.pkl")


class AvocadoSchema(BaseModel):
    firmness: float
    hue: float
    saturation: float
    brightness: float
    sound_dbL: float
    weight_g: float
    size_cm3: float
    color_category: str


@avocado_app.post("/predict")
async def predict(avocado: AvocadoSchema):
    color = avocado.color_category.strip().lower()
    color_oh = [
        1 if color == "dark green" else 0,
        1 if color == "green" else 0,
        1 if color == "purple" else 0,
    ]

    features = [
        avocado.firmness,
        avocado.hue,
        avocado.saturation,
        avocado.brightness,
        avocado.sound_dbL,
        avocado.weight_g,
        avocado.size_cm3,
        *color_oh
    ]

    x = np.array([features], dtype=float)
    x_scaled = scaler.transform(x)

    pred_label = model.predict(x_scaled)[0]

    return {"ripeness": str(pred_label)}


if __name__ == "__main__":
    uvicorn.run(avocado_app, host="127.0.0.1", port=8000)
