import io
import os
import base64
import torch
from PIL import Image
from flask import Flask, render_template, request, jsonify
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

# Maksimal pemanfaatan seluruh core CPU agar cepat
torch.set_num_threads(os.cpu_count())

app = Flask(__name__)

# 1. Konfigurasi Device (GPU jika ada, jika tidak pakai CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] Berjalan pada Device: {DEVICE}")

# 2. Load Model BRIA RMBG-1.4
print("[*] Memuat model BRIA RMBG-1.4... Mohon tunggu...")
birefnet = AutoModelForImageSegmentation.from_pretrained(
    "briaai/RMBG-1.4", trust_remote_code=True
)
birefnet.to(DEVICE)
birefnet.eval()

MODEL_DTYPE = next(birefnet.parameters()).dtype

# Transformasi Gambar (Ukuran 512x512 disesuaikan agar proses di CPU Cepat)
transform_image = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

def remove_background(pil_img: Image.Image) -> Image.Image:
    """Fungsi khusus pemrosesan background removal untuk BRIA RMBG-1.4"""
    orig_size = pil_img.size
    img_rgb = pil_img.convert("RGB")
    
    # Preprocessing
    input_tensor = transform_image(img_rgb).unsqueeze(0).to(device=DEVICE, dtype=MODEL_DTYPE)
    
    # Prediction
    with torch.no_grad():
        preds = birefnet(input_tensor)
        
        # MENGATASI ERROR 'list': Ambil elemen pertama dari list/tuple output BRIA
        if isinstance(preds, (list, tuple)):
            output_tensor = preds[0]
        else:
            output_tensor = preds
            
        # Hitung nilai sigmoid pada tensor
        pred = output_tensor.sigmoid().cpu()
        
    pred_tensor = pred.squeeze()
    
    # Konversi hasil ke Mask Transparan
    pred_pil = transforms.ToPILImage()(pred_tensor)
    mask = pred_pil.resize(orig_size, Image.Resampling.BILINEAR)
    
    # Terapkan masking transparansi ke gambar asli
    output_img = img_rgb.copy()
    output_img.putalpha(mask)
    return output_img

@app.route('/')
def index():
    return render_template('index.html')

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
    app.run(host='0.0.0.0', port=5000, debug=True)