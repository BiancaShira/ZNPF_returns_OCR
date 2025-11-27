import requests
import base64

img_path = r"C:\Users\Administrator2\Desktop\RESULTS\samples\ZNPFRETURN_133035_08-1990_Page_24.jpg"
with open(img_path, "rb") as f:
    b64 = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "model": "qwen3-vl:2b",
    "prompt": "Extract table as CSV",
    "images": [b64],
    "stream": False
}

resp = requests.post("http://localhost:11434/api/generate", json=payload)
print(resp.json())
