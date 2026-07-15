from pathlib import Path

from fastapi import FastAPI, Request, UploadFile
from fastapi.templating import Jinja2Templates

from app.classifier import WeatherClassifier

app = FastAPI()
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
classifier = WeatherClassifier()


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/result")
async def result(request: Request, file: UploadFile):
    image_bytes = await file.read()
    label, confidence = classifier.predict(image_bytes)
    return templates.TemplateResponse(request, "result.html", {
        "label": label,
        "confidence": f"{confidence * 100:.1f}",
    })
