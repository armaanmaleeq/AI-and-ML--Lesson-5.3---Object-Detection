import io
import time
import random
import base64
import requests
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
from config import HF_API_KEY


API = "https://router.huggingface.co/hf-inference/models/facebook/detr-resnet-50"

FONT = ImageFont.truetype("arial.ttf", 18)

def infer(image_bytes, retries=8):
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {"inputs": base64.b64encode(image_bytes).decode()}
    
    for _ in range(retries):
        r = requests.post(API, headers=headers, json=payload, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 503:
            time.sleep(2)
    
    raise RuntimeError("Inference failed after retries.")

def draw_boxes(image, detections, threshold=0.5):
    draw = ImageDraw.Draw(image)
    summary = {}
    
    for d in detections:
        if d["score"] < threshold:
            continue
        
        b = d["box"]
        x1, y1, x2, y2 = map(int, (b["xmin"], b["ymin"], b["xmax"], b["ymax"]))
        
        color = tuple(random.randint(80, 255) for _ in range(3))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
        
        text = f'{d["label"]} {int(d["score"]*100)}%'
        tw = draw.textlength(text, font=FONT)
        th = FONT.size + 6
        
        draw.rectangle((x1, y1 - th, x1 + tw + 8, y1), fill=color)
        draw.text((x1 + 4, y1 - th + 3), text, fill=(0, 0, 0), font=FONT)
        
        summary[d["label"]] = summary.get(d["label"], 0) + 1
    
    return summary


def main():
    while True:
        image_path = input("\nImage path (type 'exit' to quit): ")
        
        if image_path.lower() == "exit":
            print("Session terminated.")
            break
        
        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()
                
            detections = infer(image_bytes)
            
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            summary = draw_boxes(image, detections)
            
            output = f"annotated_{datetime.now():%Y%m%d_%H%M%S}.png"
            image.save(output)
            
            print(f"Annotated image saved: {output}")
            
            if summary:
                print("Detected objects:")
                for k, v in sorted(summary.items(), key=lambda x: -x[1]):
                    print(f"   {k}: {v}")
            else:
                print("No confident detection found.")
        
        except Exception as e:
            print("Processing failed:", e)
        
        print("Disclaimer: Results are AI-generated and may be imperfect.")

if __name__ == "__main__":
    main()