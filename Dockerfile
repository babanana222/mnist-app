# 1. ベースイメージ
FROM python:3.10-slim

# 2. 作業ディレクトリ
WORKDIR /app

# 3. システムパッケージのインストール (Pillowのみなら不要なため削除)
# もし今後 OpenCV(cv2) を使うことになったら、-y を付けて復活させてください

# 4. ライブラリのインストール
# ここで --extra-index-url を使い CPU版 PyTorch を指定することでビルドを高速化します
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

# 5. プログラム一式のコピー
COPY . .

# 6. ポート開放
EXPOSE 5000

# 7. 起動！
CMD ["python", "app.py"]