"""
Guardio — Credit Card Fraud Detection Pipeline API Server
Author: Ayushi Singh
Stack: Python, Scikit-learn, joblib, http.server / REST API

Provides:
- Web dashboard static asset hosting
- REST API: POST /api/predict for credit card fraud inference
- REST API: GET /api/metrics for pipeline benchmarks
"""

import http.server
import json
import os
import socketserver
import joblib
import numpy as np

PORT = 8080
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and scaler
model_path = os.path.join(BASE_DIR, 'model.joblib')
scaler_path = os.path.join(BASE_DIR, 'scaler.joblib')
meta_path = os.path.join(BASE_DIR, 'model_metadata.json')

clf = None
scaler = None
metadata = {}

if os.path.exists(model_path) and os.path.exists(scaler_path):
    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("[*] Loaded model.joblib and scaler.joblib successfully.")

if os.path.exists(meta_path):
    with open(meta_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)


class GuardioRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def do_GET(self):
        if self.path == '/api/metrics':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(metadata.get('metrics', {})).encode('utf-8'))
            return
        elif self.path == '/api/health':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "online", "model": "Guardio v1.2"}).encode('utf-8'))
            return

        return super().do_GET()

    def do_POST(self):
        if self.path == '/api/predict':
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)

            try:
                payload = json.loads(post_data.decode('utf-8'))
                features_dict = payload.get('features', {})
                feature_names = metadata.get('feature_names', [])

                feature_vec = np.array([float(features_dict.get(col, 0.0)) for col in feature_names]).reshape(1, -1)
                scaled_vec = scaler.transform(feature_vec)
                prob = float(clf.predict_proba(scaled_vec)[0, 1])
                threshold = float(metadata.get('threshold', 0.36))
                is_fraud = prob >= threshold

                response = {
                    "probability": round(prob, 4),
                    "is_fraud": bool(is_fraud),
                    "threshold": threshold,
                    "risk_level": "High-Risk Fraud" if prob >= 0.70 else ("Suspicious" if is_fraud else "Legitimate"),
                    "action": "BLOCK" if prob >= 0.70 else ("FLAG_2FA" if is_fraud else "APPROVE")
                }

                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(response).encode('utf-8'))
                return
            except Exception as e:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
                return

        self.send_response(404)
        self.end_headers()


def start_server():
    with socketserver.TCPServer(("", PORT), GuardioRequestHandler) as httpd:
        print(f"\n[+] Guardio Server running at http://localhost:{PORT}")
        print(f"[+] Web Dashboard: http://localhost:{PORT}/")
        print(f"[+] API Endpoint:  POST http://localhost:{PORT}/api/predict")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")


if __name__ == '__main__':
    start_server()
