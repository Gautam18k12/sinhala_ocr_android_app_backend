from fastapi import FastAPI
from pydantic import BaseModel
from app.pipeline import run_pipeline

app = FastAPI()

# Root route to confirm API is live
@app.get("/")
def read_root():
    return {"message": "Welcome to the Sinhala Inscription OCR & Translation API."}

class ImageRequest(BaseModel):
    image_path: str

@app.post("/translate")
def translate_inscription(req: ImageRequest):
    return run_pipeline(req.image_path)

@app.get("/test-translate")
def test_translate():
    from app.utils.translation_utils import translate_with_fallback
    result = translate_with_fallback("මම ගෙදර යමි")
    return {"translated": result}
