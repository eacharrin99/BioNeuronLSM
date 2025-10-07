import os
import urllib.request
from torchvision import datasets, transforms

# Where to store dataset
root = os.path.expanduser("~/torch_datasets")
raw_dir = os.path.join(root, "MNIST", "raw")
os.makedirs(raw_dir, exist_ok=True)

# MNIST files and URLs
urls = {
    "train-images-idx3-ubyte.gz": "https://download.pytorch.org/vision/mnist/train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": "https://download.pytorch.org/vision/mnist/train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz": "https://download.pytorch.org/vision/mnist/t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz": "https://download.pytorch.org/vision/mnist/t10k-labels-idx1-ubyte.gz",
}

# Download if missing
for fname, url in urls.items():
    fpath = os.path.join(raw_dir, fname)
    if not os.path.exists(fpath):
        print(f"Downloading {fname} ...")
        urllib.request.urlretrieve(url, fpath)
    else:
        print(f"{fname} already exists, skipping.")

# Now load the dataset (this will extract into processed/ automatically)
train_data = datasets.MNIST(
    root=root,
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

print("MNIST training data size:", len(train_data))