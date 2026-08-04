import os
import sys
import json
import re
import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
import pytesseract

app = Flask(__name__)

# --- DETEKSI SISTEM OPERASI UNTUK TESSERACT ---
# Jika di Windows, arahkan ke folder program files laptopmu.
# Jika di Linux (Render), biarkan sistem mencari otomatis.
if sys.platform.startswith('win'):
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_white_on_colored_bg(img):
    b, g, r = cv2.split(img)
    diff = cv2.addWeighted(g, 0.5, b, 0.5, 0)
    diff = cv2.subtract(diff, (r // 2))
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    return norm

def extract_white_pixels_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 0, 160])
    upper_white = np.array([180, 80, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)
    inverted = cv2.bitwise_not(mask)
    return inverted

def preprocess_standard(img):
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )
    return binary

def preprocess_for_white_text(img):
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    white_mask = extract_white_pixels_mask(img)
    kernel = np.ones((2, 2), np.uint8)
    dilated = cv2.dilate(cv2.bitwise_not(white_mask), kernel, iterations=1)
    result = cv2.bitwise_not(dilated)
    return result

def preprocess_channel_diff(img):
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    diff = extract_white_on_colored_bg(img)
    kernel_sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(diff, -1, kernel_sharpen)
    _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def has_nim_pattern(text):
    return bool(re.search(r'[A-Z]\d{6,11}|\d{8,12}', text.upper()))

def score_text(text):
    clean = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    words = [w for w in clean.split() if len(w) >= 2]
    score = len(words)
    if has_nim_pattern(text):
        score += 100
    return score

# --- ROUTE UTAMA API UNTUK FORM WEB ---
@app.route('/ocr', methods=['POST'])
def process_ocr_api():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "Tidak ada file gambar yang dikirim"}), 400
    
    file = request.files['file']
    
    try:
        # Konversi file upload langsung ke format OpenCV numpy array (tanpa simpan di disk Render)
        file_bytes = np.fromstring(file.read(), np.uint8)
        img_cv = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img_cv is None:
            return jsonify({"status": "error", "message": "Format gambar tidak valid"}), 400

        config_block  = r'--oem 3 --psm 6 -l ind+eng'
        config_sparse = r'--oem 3 --psm 11 -l ind+eng'
        candidates = []

        # --- Metode 1: White mask ---
        try:
            proc1 = preprocess_for_white_text(img_cv)
            for cfg in [config_block, config_sparse]:
                t = pytesseract.image_to_string(Image.fromarray(proc1), config=cfg)
                if t.strip(): candidates.append(t)
        except Exception: pass

        # --- Metode 2: Diferensi channel warna ---
        try:
            proc2 = preprocess_channel_diff(img_cv)
            t = pytesseract.image_to_string(Image.fromarray(proc2), config=config_block)
            if t.strip(): candidates.append(t)
        except Exception: pass

        # --- Metode 3: Preprocessing standar ---
        try:
            proc3 = preprocess_standard(img_cv)
            t = pytesseract.image_to_string(Image.fromarray(proc3), config=config_block)
            if t.strip(): candidates.append(t)
        except Exception: pass

        # --- Metode 4: Gambar asli ---
        try:
            # Karena file pointer sudah dibaca, kita convert dari OpenCV array
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            t = pytesseract.image_to_string(Image.fromarray(img_rgb), config=config_block)
            if t.strip(): candidates.append(t)
        except Exception: pass

        if not candidates:
            return jsonify({"status": "error", "message": "Tidak ada teks yang berhasil dibaca."})

        # Pilih kandidat terbaik
        best = max(candidates, key=score_text)
        clean_text = re.sub(r'[^a-zA-Z0-9\s]', '', best)

        return jsonify({
            "status": "success",
            "text": clean_text
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    # Menyesuaikan port dinamis milik Render
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
