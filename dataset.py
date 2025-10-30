import os
import json
import zipfile
from getpass import getpass
from IPython.display import clear_output

!pip install kaggle torch torchvision torchaudio pillow matplotlib tqdm --quiet

username = input("Enter your Kaggle username: ").strip()
key = getpass("Enter your Kaggle API key (hidden): ")

os.environ['KAGGLE_CONFIG_DIR'] = "/content"
kaggleConfigPath = "/content/kaggle.json"

creds = {"username": username, "key": key}
with open(kaggleConfigPath, "w") as f:
    json.dump(creds, f)
!chmod 600 /content/kaggle.json

datasetSlug = "labledata/ghibli-dataset"
datasetRoot = "/content/dataset"

print("Downloading Ghibli dataset from Kaggle...")
!kaggle datasets download -d {datasetSlug} -p /content --force
clear_output()

zipFiles = [f for f in os.listdir("/content") if f.endswith(".zip")]
for zipFile in zipFiles:
    with zipfile.ZipFile(os.path.join("/content", zipFile), 'r') as zipRef:
        zipRef.extractall(datasetRoot)
        print(f"Extracted {zipFile}")

print("\nDataset extracted to:", datasetRoot)
print("Folder structure preview:\n")
for root, dirs, files in os.walk(datasetRoot):
    level = root.replace(datasetRoot, '').count(os.sep)
    indent = ' ' * 4 * level
    print(f"{indent}{os.path.basename(root)}/")
    subIndent = ' ' * 4 * (level + 1)
    for f in files[:4]:
        print(f"{subIndent}{f}")
    if level >= 2:
        break