import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ==========================================
# 1. モデルの定義 (外部からインポート可能)
# ==========================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 特徴抽出部: 畳み込み層
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # プーリング層
        self.pool = nn.MaxPool2d(2, 2)
        
        # 結合部: 全結合層
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # [28x28] -> [14x14]
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # [14x14] -> [7x7]
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        x = x.view(-1, 64 * 7 * 7) # フラット化
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ==========================================
# 2. データの準備用関数
# ==========================================
def prepare_mnist(batch_size=64):
    root_path = './data'
    transform = transforms.ToTensor()
    
    train_dataset = torchvision.datasets.MNIST(
        root=root_path, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root=root_path, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

# ==========================================
# 3. 学習・評価用メイン処理
# ==========================================
def train_and_save():
    # デバイスの設定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")

    # データのロード
    train_loader, test_loader = prepare_mnist()

    # モデル、損失関数、最適化手法の設定
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 5

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # テストデータでの評価
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(train_loader):.4f} Test Accuracy: {accuracy:.2f}%")

    # モデルの重みを保存
    torch.save(model.state_dict(), 'mnist_model.pth')
    print("学習完了：'mnist_model.pth' を保存しました！")

# ------------------------------------------
# 直接実行されたときだけ学習を回す
# ------------------------------------------
if __name__ == "__main__":
    train_and_save()