# 🐾 Animal Faces Classifier

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-000?style=for-the-badge&logo=apachenetbeanside&logoColor=white)
![Made with Love](https://img.shields.io/badge/Made%20with-%E2%9D%A4-red?style=for-the-badge)

<p align="center">
  <img src="docs/animal-faces-loop.gif" alt="Animal Faces training animation" width="78%" />
  <br/>
  <i>Drop in your own GIF/demo inside <code>docs/animal-faces-loop.gif</code> to bring this README to life.</i>
</p>

## ✨ Project Overview
A compact PyTorch pipeline that learns to recognize cat, dog, and wild animal faces from the AFHQ dataset. The notebook walks through:
- building a labeled dataframe from folder paths,
- encoding classes with `LabelEncoder`,
- splitting data stratified by class distribution,
- crafting custom transforms + dataset objects,
- training a lightweight CNN end to end.

## 🗂 Dataset Snapshot
```
animal-faces/
└── afhq/
    ├── train/
    │   ├── cat/
    │   ├── dog/
    │   └── wild/
    └── val/
        ├── cat/
        ├── dog/
        └── wild/
```
> Each sub-folder should contain RGB images. The notebook currently loads everything from `animal-faces/afhq/train`; feel free to extend it to `val/` for evaluation.

## 🚀 Quick Start
1. **Create environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. **Install dependencies**
   ```bash
   pip install torch torchvision scikit-learn matplotlib pandas numpy pillow
   ```
3. **Launch the notebook**
   ```bash
   jupyter notebook model.ipynb
   ```

## 🧠 Training Pipeline Highlights
```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),  # augmentation for robustness
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```
- **Custom Dataset**: wraps image paths + labels, opens via PIL, outputs tensors.
- **DataLoader**: batches of 32 with shuffling + pinning configurable.
- **Model**: 3-block CNN (`Conv → ReLU → MaxPool`) feeding a dropout-regularized classifier.
- **Loss/Optimizer**: `CrossEntropyLoss` + `Adam(lr=1e-3)`.

## 📈 Train & Monitor
Inside `model.ipynb`, run the training cell:
```python
for epoch in range(epochs):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
```
Add validation loops + `matplotlib` curves to visualize loss/accuracy progression.

## 🔍 Evaluate & Infer
```python
model.eval()
with torch.no_grad():
    img, label = val_dataset[0]
    preds = model(img.unsqueeze(0).to(device))
    predicted = preds.argmax(dim=1).item()
```
Map `predicted` back to class names via the saved label encoder to display readable results.

## 📁 Repository Layout
```
.
├── animal-faces/          # dataset root
├── model.ipynb            # end-to-end training notebook
├── data.ipynb             # any exploratory work (optional)
├── animal_model.pth       # saved weights after training
├── docs/                  # add GIFs/screenshots here
└── README.md              # you are here
```

## 🛣️ Roadmap
- [ ] Add validation loop + accuracy metrics
- [ ] Log training via TensorBoard or Weights & Biases
- [ ] Export to TorchScript / ONNX for deployment
- [ ] Build a Streamlit/Gradio demo for quick experimentation

## 🤝 Connect
- GitHub: [pawan941394](https://github.com/pawan941394)
- LinkedIn: [Pawan Kumar](https://www.linkedin.com/in/pawan941394/)

If this project helps you, consider ⭐ starring the repo. Happy training! 🐶🐱🦊
