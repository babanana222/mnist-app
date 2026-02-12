import io
import base64
import os
from datetime import datetime
import torch
import torchvision.transforms as transforms
from flask import Flask, request, jsonify, render_template
from flask_sqlalchemy import SQLAlchemy
from PIL import Image, ImageOps
from predict import MNISTPredictor

app = Flask(__name__)

# --- データベース設定 ---
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    image_data = db.Column(db.Text, nullable=False)
    predicted_digit = db.Column(db.Integer, nullable=False)
    correct_digit = db.Column(db.Integer, nullable=True)
    confidence = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now)

# 初回起動時にテーブルを作成
with app.app_context():
    db.create_all()

# --- 予測器の準備 ---
predictor = MNISTPredictor(model_path='./mnist_model.pth')

def transform_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGBA')
    canvas = Image.new('RGBA', image.size, (255, 255, 255))
    image = Image.alpha_composite(canvas, image).convert('L')
    image = ImageOps.invert(image)
    image = image.resize((28, 28), Image.BILINEAR)
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    return transform(image).unsqueeze(0)

# --- ルート定義 ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json.get('image')
    if not data:
        return jsonify({'error': 'No image data'}), 400

    try:
        header, encoded = data.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        input_tensor = transform_image(image_bytes)
        digit, confidence = predictor.predict(input_tensor)

        new_record = PredictionHistory(
            image_data=data,
            predicted_digit=int(digit),
            confidence=float(confidence)
        )
        db.session.add(new_record)
        db.session.commit()

        return jsonify({
            'id': new_record.id,
            'digit': int(digit),
            'confidence': float(confidence)
        })
    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/history')
def get_history():
    histories = PredictionHistory.query.order_by(PredictionHistory.created_at.desc()).limit(10).all()
    results = [
        {
            "digit": h.predicted_digit, 
            "confidence": h.confidence, 
            "time": h.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            "correct": h.correct_digit
        }
        for h in histories
    ]
    return jsonify(results)

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.json
    record_id = data.get('id')
    correct_digit = data.get('correct_digit')

    record = PredictionHistory.query.get(record_id)
    if record:
        record.correct_digit = correct_digit
        db.session.commit()
        return jsonify({'message': 'Feedback saved!'})
    return jsonify({'error': 'Record not found'}), 404

# --- サーバー起動（必ず一番最後に書く！） ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)