import os
from PIL import Image
import torch
from torchvision import transforms
import matplotlib.pyplot as plt
from google.colab import files


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelPath = "ghibliGenerator_final.pth"
outputPath = "converted_ghibli.png"
imageSize = 256

transform = transforms.Compose([
    transforms.Resize((imageSize, imageSize)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

def loadImage(path):
    img = Image.open(path).convert("RGB")
    return img

def tensorToPIL(tensor):
    t = tensor.detach().cpu().squeeze(0)
    t = (t * 0.5) + 0.5
    t = t.clamp(0,1)
    return transforms.ToPILImage()(t)

uploaded = files.upload()
inputImagePath = list(uploaded.keys())[0]
print(f"Uploaded file: {inputImagePath}")

generator = GeneratorUNet().to(device)
generator.load_state_dict(torch.load(modelPath, map_location=device))
generator.eval()

inputImg = loadImage(inputImagePath)
inputTensor = transform(inputImg).unsqueeze(0).to(device)
with torch.no_grad():
    outTensor = generator(inputTensor)
outPIL = tensorToPIL(outTensor)
outPIL.save(outputPath)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].set_title("Original")
axes[1].set_title("Ghibli Style")
axes[0].imshow(inputImg.resize((imageSize, imageSize)))
axes[1].imshow(outPIL)
axes[0].axis("off")
axes[1].axis("off")
plt.show()

print("✅ Converted image saved as:", outputPath)
files.download(outputPath)
