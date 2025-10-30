## Ghibli-Converter

A small PyTorch project that converts photos into a Studio Ghibli-like style using a Pix2Pix-style U-Net generator + discriminator training loop. The repository contains helper scripts for downloading the dataset (Kaggle), training the model, and running inference (Colab-oriented).

## Repository structure

- `dataset.py` — Colab helper to download and extract the Kaggle Ghibli dataset (uses Kaggle API).
- `train.py` — Training script: defines the paired dataset loader, U-Net generator, discriminator, training loop, checkpoints, and sample output saving.
- `inference.py` — Colab-style inference script to upload an image, run the generator, and download the converted image.
- `requirements.txt` — Python dependencies used by the project.

## Quick summary / contract

- Input: paired (original, ghibli-stylized) image folders for training. Single RGB image for inference.
- Output: trained generator checkpoint(s) (`ghibliGenerator_epoch{n}.pth`, `ghibliGenerator_final.pth`) and sample/converted images (e.g. `converted_ghibli.png`, `outputs/epoch_..._sample.png`).
- Success: model trains without errors, checkpoints get written, inference produces an image file.

## Requirements

- Python 3.8+ recommended
- CUDA-enabled GPU recommended for training
- Install dependencies:

```powershell
pip install -r requirements.txt
```

Notes about `requirements.txt`:
- It references `torchaudio` with a PyTorch wheel index for CUDA 12.1 — adjust to your CUDA/tooling version if necessary. The file also lists `torch`, `torchvision`, `tqdm`, `rich`, `pillow`, and `sympy`.

## Dataset

The project expects the dataset in a paired-folder format under a `training` and `validation` directory inside the dataset root. The included `dataset.py` is designed to run on Google Colab and will:

- Prompt for Kaggle username and API key (it writes a `kaggle.json` to `/content`),
- Download dataset with slug `labledata/ghibli-dataset`, and
- Extract files to `/content/dataset`.

If you prefer to download locally, create a `kaggle.json` file in your home directory or follow Kaggle's instructions, then place the extracted dataset at the path expected by `train.py` (default in the scripts):

`/content/dataset/Ghibli/training` and `/content/dataset/Ghibli/validation`

Or adapt the `trainFolder`/`valFolder` variables in `train.py` to point to your local dataset path.

Each paired sample folder is expected to contain two images named `o.png` (original/photo) and `g.png` (Ghibli style) based on the `PairedDataset` implementation.

## Training

Open `train.py` in a Python environment with the dependencies installed. The script currently runs immediately when executed and uses the following defaults:

- `batchSize = 8`
- `imageSize = 256`
- `numEpochs = 500`
- `device = cuda if available else cpu`

During training:
- Sample images are saved to the `outputs` directory every 10 epochs (e.g. `outputs/epoch_10_sample.png`).
- Checkpoints are saved every 25 epochs (e.g. `ghibliGenerator_epoch25.pth`) and the final model is saved as `ghibliGenerator_final.pth`.

To run training locally (example):

```powershell
# from repo root
python train.py
```

Notes:
- `train.py` uses simple hard-coded paths and parameters. For production or reproducible experiments, consider wrapping training in a proper CLI (e.g., argparse) and adding checkpoint/resume support.
- GPU is highly recommended. Training on CPU will be very slow.

## Inference

`inference.py` is written for Colab and uses `google.colab.files` for upload/download. It expects a generator checkpoint (`ghibliGenerator_final.pth`) in the repo root and will produce `converted_ghibli.png`.

Colab usage:

1. Upload `ghibliGenerator_final.pth` to the Colab session (or mount Drive).
2. Run `inference.py` in the Colab cell or upload via the script; it will prompt to upload an input image and then download the converted image.

Local usage:

1. Replace the `google.colab.files` upload/download code with a local file path reader/writer. Example minimal changes:
   - Remove `from google.colab import files` and `uploaded = files.upload()`.
   - Set `inputImagePath = 'path/to/your/input.jpg'` (or accept CLI arg).
   - Skip calling `files.download(outputPath)` — the script will save `converted_ghibli.png` in the working directory.

2. Run:

```powershell
python inference.py
```

Make sure `ghibliGenerator_final.pth` is present in the same folder.

## Notes & Next steps

- The scripts were authored for interactive Colab workflows. If you want to run this as a reproducible local project, I recommend:
  - Add an `argparse` interface for `train.py` and `inference.py`.
  - Replace Colab-specific utilities with local equivalents.
  - Add a quick script to convert/download Kaggle dataset locally, or run `dataset.py` inside Colab only.
  - Add unit tests for data loading and small integration tests for the model save/load flow.

## License

This repository doesn't include a license file. Add one (e.g., MIT) if you plan to publish or share the project.

## Contact

If you need me to turn the scripts into true CLIs, add argument parsing, or prepare a Colab notebook with ready-to-run cells, open an issue or request and I can implement that.
