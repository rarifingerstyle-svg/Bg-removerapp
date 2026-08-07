from flask import Flask, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "message": "Python Serverless Function running properly on Vercel"
    })

# Opsional jika Anda memanggil endpoint root /api
@app.route('/api', methods=['GET'])
def index():
    return jsonify({"status": "API is online"})

# PENTING: Jangan sertakan app.run() untuk Vercel Serverless!
