import urllib.request
import os

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
path = "data/shakespeare.txt"

os.makedirs("data", exist_ok=True)
urllib.request.urlretrieve(url, path)
size_kb = os.path.getsize(path) / 1024
print(f"Downloaded: {path} ({size_kb:.1f} KB)")
