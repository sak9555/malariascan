"""One-page PDF screening report for a health worker."""
import io, datetime
import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def build_pdf(result, annotated_bgr, filename="smear.jpg", gradcam_bgr=None):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    c.setFont("Helvetica-Bold", 18); c.drawString(2 * cm, h - 2 * cm, "MalariaScan AI - Screening Report")
    c.setFont("Helvetica", 9); c.drawString(2 * cm, h - 2.6 * cm, f"File: {filename}    Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}")
    y = h - 4 * cm
    if result["status"] != "OK":
        c.setFont("Helvetica-Bold", 13); c.drawString(2 * cm, y, "Image rejected - no result")
        c.setFont("Helvetica", 11); c.drawString(2 * cm, y - 0.8 * cm, result.get("message", "")[:95])
    else:
        c.setFont("Helvetica-Bold", 22); c.drawString(2 * cm, y, f"Parasitemia {result['parasitemia_pct']}%")
        c.setFont("Helvetica", 11)
        lo, hi = result["parasitemia_ci95_pct"]
        lines = [f"Risk band: {result['risk_band']}   (95% interval {lo}% - {hi}%)",
                 f"Cells counted: {result['cells_counted']}   Infected: {result['infected']}   Uncertain: {result['uncertain']}   Healthy: {result['healthy']}",
                 f"Confident-only count: {result['parasitemia_confident_only_pct']}%   Upper bound: {result['parasitemia_upper_bound_pct']}%",
                 "HUMAN REVIEW NEEDED" if result["needs_human_review"] else "No review flag raised"]
        for i, t in enumerate(lines):
            c.drawString(2 * cm, y - (1 + i * 0.6) * cm, t)
        ok, png = cv2.imencode(".png", annotated_bgr)
        side = 12 * cm
        c.drawImage(ImageReader(io.BytesIO(png.tobytes())), 2 * cm, y - 3.6 * cm - side, side, side)
        c.setFont("Helvetica", 9)
        c.drawString(15 * cm, y - 5 * cm, "Red = infected"); c.drawString(15 * cm, y - 5.5 * cm, "Orange = uncertain")
        c.drawString(15 * cm, y - 6 * cm, "Green = healthy")
        if gradcam_bgr is not None:
            ok2, png2 = cv2.imencode(".png", gradcam_bgr)
            gh = 7 * cm; gw = gh * gradcam_bgr.shape[1] / gradcam_bgr.shape[0]
            c.drawImage(ImageReader(io.BytesIO(png2.tobytes())), 2 * cm, 2.8 * cm, gw, gh)
            c.setFont("Helvetica", 9)
            c.drawString(2 * cm + gw + 0.5 * cm, 8.8 * cm, "Most suspicious cells. Left: the cell. Right: heat-map of what the")
            c.drawString(2 * cm + gw + 0.5 * cm, 8.3 * cm, "neural network looked at (red = evidence for 'infected').")
            c.drawString(2 * cm + gw + 0.5 * cm, 7.8 * cm, "A visual aid for the reviewer, not proof of a parasite.")
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(2 * cm, 2 * cm, result["disclaimer"][:110])
    c.drawString(2 * cm, 1.5 * cm, "Trained on synthetic data unless retrained on real slides; see README for validation limits.")
    c.showPage(); c.save()
    return buf.getvalue()
