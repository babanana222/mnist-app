import io
import base64
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from app import app, db, PredictionHistory, transform_image
from mnist import SimpleCNN

def evaluate(model, inputs, labels):
    model.eval()
    with torch.no_grad():
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        correct = (predicted == labels).sum().item()
        accuracy = (correct / labels.size(0)) * 100
    return accuracy

def retrain_and_plot():
    with app.app_context():
        # 1. ユーザーが正解を教えたデータのみを取得
        records = PredictionHistory.query.filter(PredictionHistory.correct_digit.isnot(None)).all()
        
        if len(records) < 2:
            print("比較用のデータが少なすぎます。もう少し正解を教えてから実行してください。")
            return

        inputs = []
        labels = []
        for r in records:
            header, encoded = r.image_data.split(",", 1)
            image_bytes = base64.b64decode(encoded)
            inputs.append(transform_image(image_bytes))
            labels.append(r.correct_digit)

        inputs = torch.cat(inputs)
        labels = torch.tensor(labels)

        # 2. モデルをロード
        model = SimpleCNN()
        model.load_state_dict(torch.load('mnist_model.pth', map_location='cpu'))

        # 3. 学習前の精度を計測
        acc_before = evaluate(model, inputs, labels)
        print(f"再学習前の正解率: {acc_before:.2f}%")

        # 4. 再学習実行
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0005)
        
        losses = []
        for epoch in range(10): # 変化を見やすくするため少し多めに回す
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            print(f'Epoch {epoch+1}, Loss: {loss.item():.4f}')

        # 5. 学習後の精度を計測
        acc_after = evaluate(model, inputs, labels)
        print(f"再学習後の正解率: {acc_after:.2f}%")

        # 6. 結果を保存
        torch.save(model.state_dict(), 'mnist_model.pth')

        # 7. グラフの作成
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 左側：精度の変化（棒グラフ）
        ax1.bar(['Before', 'After'], [acc_before, acc_after], color=['gray', 'skyblue'])
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_title('Improvement on Feedback Data')
        ax1.set_ylim(0, 105)
        for i, v in enumerate([acc_before, acc_after]):
            ax1.text(i, v + 2, f"{v:.1f}%", ha='center', fontsize=12)

        # 右側：損失の減少（線グラフ）
        ax2.plot(losses, marker='o', color='orange')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('Learning Progress (Loss)')

        plt.tight_layout()
        plt.savefig('learning_report.png') # 👈 コンテナ内に画像を保存
        print("グラフ 'learning_report.png' を作成しました。")

if __name__ == '__main__':
    retrain_and_plot()