import torch
from PIL import Image, ImageOps
import torchvision.transforms as transforms
from predict import MNISTPredictor

def test_inference(image_path):
    # 1. 予測器のインスタンス化
    predictor = MNISTPredictor(model_path='./mnist_model.pth')

    # 2. 画像の読み込みと前処理
    # 'L' はグレースケール（白黒）モード
    img = Image.open(image_path).convert('L')
    
    # 【重要】もし画像が「白背景に黒文字」なら、下の行のコメントを外して反転させてください
    img = ImageOps.invert(img)

    # MNISTの形式（28x28）に合わせて変換
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) # 学習時と同じ正規化
    ])
    
    input_tensor = transform(img).unsqueeze(0) # バッチ次元を追加 [1, 1, 28, 28]

    # 3. 推論実行
    digit, confidence = predictor.predict(input_tensor)

    print("-" * 30)
    print(f"画像ファイル: {image_path}")
    print(f"推論結果: {digit}")
    print(f"確信度  : {confidence*100:.2f}%")
    print("-" * 30)

if __name__ == "__main__":
    # ここにテストしたい画像パスを指定
    test_inference('test_digit.png')