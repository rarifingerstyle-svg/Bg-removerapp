import io
import os
import base64
import torch
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS  # Tambahan untuk mengizinkan akses dari Vercel
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

# Maksimal pemanfaatan seluruh core CPU
torch.set_num_threads(os.cpu_count())

app = Flask(__name__)
CORS(app)  # Aktifkan CORS untuk seluruh endpoint

# Config Device & Model
torch.set_float32_matmul_precision("high")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[*] Memuat model BiRefNet pada {DEVICE}...")
birefnet = AutoModelForImageSegmentation.from_pretrained(
    "ZhengPeng7/BiRefNet", trust_remote_code=True
)
birefnet.to(DEVICE)
birefnet.eval()

MODEL_DTYPE = next(birefnet.parameters()).dtype

# Optimasi 512x512 agar cepat diproses di CPU Render
transform_image = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def remove_background(pil_img: Image.Image) -> Image.Image:
    orig_size = pil_img.size
    img_rgb = pil_img.convert("RGB")
    
    input_tensor = transform_image(img_rgb).unsqueeze(0).to(device=DEVICE, dtype=MODEL_DTYPE)
    
    with torch.no_grad():
        preds = birefnet(input_tensor)
        while isinstance(preds, (list, tuple)):
            preds = preds[-1]
        pred = preds.sigmoid().cpu()
        
    pred_tensor = pred.squeeze()
    pred_pil = transforms.ToPILImage()(pred_tensor)
    mask = pred_pil.resize(orig_size, Image.Resampling.BILINEAR)
    
    output_img = img_rgb.copy()
    output_img.putalpha(mask)
    return output_img

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200

@app.route('/api/remove-bg', methods=['POST'])
def api_remove_bg():
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file gambar yang diunggah'}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'File belum dipilih'}), 400

    try:
        input_image = Image.open(file.stream)
        output_image = remove_background(input_image)
        
        buffered = io.BytesIO()
        output_image.save(buffered, format="PNG")
        img_b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'result': f"data:image/png;base64,{img_b64}"
        })

    except Exception as e:
        print(f"[ERROR] {e}")
        return jsonify({'error': f"Gagal memproses gambar: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)