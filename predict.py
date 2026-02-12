import torch
import torch.nn.functional as F
from mnist import SimpleCNN # 定義を別ファイルにしておくと共有しやすい

class MNISTPredictor:
    def __init__(self, model_path = './mnist_model.pth'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SimpleCNN().to(self.device)
        # 保存したパラメータの読み込み
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval() # 👈 これが「凍結」の宣言（Dropoutなどを無効化）

    def predict(self, input_tensor):
        with torch.no_grad(): # 👈 勾配計算をオフにしてメモリ節約
            output = self.model(input_tensor.to(self.device))
            # 確率に変換して、最も高いインデックスと信頼度を返す
            probabilities = F.softmax(output, dim=1)
            confidence, prediction = torch.max(probabilities, 1)
        return prediction.item(), confidence.item()