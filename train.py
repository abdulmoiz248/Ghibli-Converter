
import os
from glob import glob
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm
from rich.console import Console

console = Console()

datasetRoot = "/content/dataset/Ghibli"
trainFolder = os.path.join(datasetRoot, "training")
valFolder = os.path.join(datasetRoot, "validation")
batchSize = 8
imageSize = 256
numEpochs = 500
lrG = 0.0002
lrD = 0.0001
beta1 = 0.5
lambdaL1 = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
outDir = "outputs"
os.makedirs(outDir, exist_ok=True)

class PairedDataset(Dataset):
    def __init__(self, rootFolder, transform=None):
        self.rootFolder = rootFolder
        self.subfolders = sorted(
            [os.path.join(rootFolder, d) for d in os.listdir(rootFolder)
             if os.path.isdir(os.path.join(rootFolder, d))]
        )
        self.transform = transform
    def __len__(self):
        return len(self.subfolders)
    def __getitem__(self, idx):
        folder = self.subfolders[idx]
        oPath = os.path.join(folder, "o.png")
        gPath = os.path.join(folder, "g.png")
        oImg = Image.open(oPath).convert("RGB")
        gImg = Image.open(gPath).convert("RGB")
        if self.transform:
            oImg = self.transform(oImg)
            gImg = self.transform(gImg)
        return oImg, gImg

transform = transforms.Compose([
    transforms.Resize((imageSize, imageSize)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

trainDataset = PairedDataset(trainFolder, transform=transform)
valDataset = PairedDataset(valFolder, transform=transform)
trainLoader = DataLoader(trainDataset, batch_size=batchSize, shuffle=True, num_workers=2, pin_memory=True)
valLoader = DataLoader(valDataset, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

def weightsInit(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

class UNetDown(nn.Module):
    def __init__(self, inChannels, outChannels, normalize=True):
        super().__init__()
        layers = [nn.Conv2d(inChannels, outChannels, 4, 2, 1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(outChannels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.model = nn.Sequential(*layers)
    def forward(self, x):
        return self.model(x)

class UNetUp(nn.Module):
    def __init__(self, inChannels, outChannels, dropout=0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(inChannels, outChannels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    def forward(self, x, skipInput):
        x = self.model(x)
        x = torch.cat((x, skipInput), 1)
        return x

class GeneratorUNet(nn.Module):
    def __init__(self, inChannels=3, outChannels=3):
        super().__init__()
        self.down1 = UNetDown(inChannels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512)
        self.down5 = UNetDown(512, 512)
        self.down6 = UNetDown(512, 512)
        self.down7 = UNetDown(512, 512)
        self.down8 = UNetDown(512, 512, normalize=False)
        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 512, dropout=0.5)
        self.up4 = UNetUp(1024, 512)
        self.up5 = UNetUp(1024, 256)
        self.up6 = UNetUp(512, 128)
        self.up7 = UNetUp(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, outChannels, 4, 2, 1),
            nn.Tanh()
        )
    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        return self.final(u7)

class Discriminator(nn.Module):
    def __init__(self, inChannels=6):
        super().__init__()
        def discBlock(inC, outC, normalization=True):
            layers = [nn.Conv2d(inC, outC, 4, 2, 1, bias=False)]
            if normalization:
                layers.append(nn.BatchNorm2d(outC))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)
        self.model = nn.Sequential(
            discBlock(inChannels, 64, normalization=False),
            discBlock(64, 128),
            discBlock(128, 256),
            discBlock(256, 512),
            nn.Conv2d(512, 1, 4, 1, 1, bias=False)
        )
    def forward(self, imgA, imgB):
        x = torch.cat((imgA, imgB), 1)
        return self.model(x)

generator = GeneratorUNet().to(device)
discriminator = Discriminator().to(device)
generator.apply(weightsInit)
discriminator.apply(weightsInit)

criterionGAN = nn.BCEWithLogitsLoss().to(device)
criterionL1 = nn.L1Loss().to(device)

optimizerG = torch.optim.Adam(generator.parameters(), lr=lrG, betas=(beta1, 0.999))
optimizerD = torch.optim.Adam(discriminator.parameters(), lr=lrD, betas=(beta1, 0.999))

console.print(f"[bold cyan]Training on {device} for {numEpochs} epochs[/bold cyan]")

for epoch in range(1, numEpochs+1):
    generator.train()
    epochGLoss = 0.0
    epochDLoss = 0.0
    progressBar = tqdm(trainLoader, desc=f"Epoch {epoch}/{numEpochs}", leave=False)
    for i, (realA, realB) in enumerate(progressBar):
        realA, realB = realA.to(device), realB.to(device)
        optimizerD.zero_grad()
        predReal = discriminator(realA, realB)
        valid = torch.ones_like(predReal, device=device)
        lossDReal = criterionGAN(predReal, valid)
        fakeB = generator(realA)
        predFake = discriminator(realA, fakeB.detach())
        fake = torch.zeros_like(predFake, device=device)
        lossDFake = criterionGAN(predFake, fake)
        lossD = (lossDReal + lossDFake) * 0.5
        lossD.backward()
        optimizerD.step()

        optimizerG.zero_grad()
        predFakeForG = discriminator(realA, fakeB)
        validForG = torch.ones_like(predFakeForG, device=device)
        lossGAdv = criterionGAN(predFakeForG, validForG)
        lossG_L1 = criterionL1(fakeB, realB) * lambdaL1
        lossG = lossGAdv + lossG_L1
        lossG.backward()
        optimizerG.step()

        epochGLoss += lossG.item()
        epochDLoss += lossD.item()
        progressBar.set_postfix(G=float(lossG.item()), D=float(lossD.item()))

    avgGLoss = epochGLoss / len(trainLoader)
    avgDLoss = epochDLoss / len(trainLoader)
    console.log(f"[green]Epoch {epoch}/{numEpochs}[/green] | G: {avgGLoss:.4f} | D: {avgDLoss:.4f}")

    if epoch % 10 == 0 or epoch == 1:
        generator.eval()
        with torch.no_grad():
            sampleA, sampleB = next(iter(valLoader))
            sampleA = sampleA.to(device)
            fakeSample = generator(sampleA)
            concat = torch.cat([sampleA, fakeSample, sampleB.to(device)], dim=0)
            save_image((concat + 1) / 2.0, os.path.join(outDir, f"epoch_{epoch}_sample.png"), nrow=3)
        console.log(f"[yellow]Saved sample image for epoch {epoch}[/yellow]")

    if epoch % 25 == 0:
        torch.save(generator.state_dict(), f"ghibliGenerator_epoch{epoch}.pth")
        torch.save(discriminator.state_dict(), f"ghibliDiscriminator_epoch{epoch}.pth")
        console.log(f"[bold blue]Checkpoint saved at epoch {epoch}[/bold blue]")

torch.save(generator.state_dict(), "ghibliGenerator_final.pth")
console.print("[bold green]Training complete![/bold green]")
