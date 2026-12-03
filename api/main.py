import base64, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, joblib
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from src.pipeline import analyze
from src.report import build_pdf

app = FastAPI(title="MalariaScan API", version="2.0",
              description="Screening aid for malaria blood smears. Not a diagnosis.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
BUNDLE = joblib.load(os.path.join(os.path.dirname(__file__), "..", "models", "bundle.joblib"))
MAX_BYTES = 8 * 1024 * 1024


async def read_image(file: UploadFile):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 8 MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not a valid image file")
    h, w = img.shape[:2]
    if max(h, w) > 1600:  # keep processing time bounded on the free server
        s = 1600 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


@app.get("/health")
def health():
    return {"status": "ok", "model": "MalariaScan v2 (CNN + gradient boosting)"}


@app.post("/analyze")
async def analyze_ep(file: UploadFile = File(...)):
    img = await read_image(file)
    r = analyze(img, BUNDLE)
    vis = r.pop("_annotated", None)
    cam = r.pop("_gradcam", None)
    if vis is not None:
        ok, png = cv2.imencode(".png", vis)
        r["annotated_png_base64"] = base64.b64encode(png.tobytes()).decode()
    if cam is not None:
        ok, png = cv2.imencode(".png", cam)
        r["gradcam_png_base64"] = base64.b64encode(png.tobytes()).decode()
    return r


@app.post("/report")
async def report_ep(file: UploadFile = File(...)):
    img = await read_image(file)
    r = analyze(img, BUNDLE)
    vis = r.pop("_annotated", img)
    cam = r.pop("_gradcam", None)
    return Response(build_pdf(r, vis, file.filename or "smear", cam), media_type="application/pdf",
                    headers={"Content-Disposition": "attachment; filename=malariascan_report.pdf"})
