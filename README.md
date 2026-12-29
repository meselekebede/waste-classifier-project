# Waste classification with ResNet-34

**Computer vision · PyTorch · Transfer learning · Streamlit**

Upload a photo of a single item to compare six possible labels. The app displays the highest-scoring class alongside a chart for cardboard, glass, metal, paper, plastic and trash.

[Streamlit deployment](https://waste-classifier-project.streamlit.app/) · [App](app.py) · [Inference](predict_waste.py) · [Training](resnet_train.py)

<img src="docs/images/demo.png" width="660" alt="Streamlit upload screen listing the six supported materials and a file picker">

*Local Streamlit interface preview with model loading skipped. No prediction is shown.*

## Run the app locally

Use Python 3.10 for the pinned PyTorch and torchvision versions. Install Git LFS before cloning so Git can retrieve the model weights.

```sh
git lfs install
git clone https://github.com/meselekebede/waste-classifier-project.git
cd waste-classifier-project
git lfs pull
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the following commands in that environment.

```sh
python -m pip install -r requirements.txt "numpy<2" tqdm
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501/) and upload a JPG, JPEG or PNG. Try two views of the same item against different backgrounds and compare the score distributions.

**Setup checks**

- `best_resnet_model.pth` must contain real weights. If it is a short text pointer, run `git lfs pull` and check LFS access. Only load trusted checkpoints.
- The repository has two dependency files differing only in capitalization. Prefer lowercase `requirements.txt`. A case-sensitive checkout avoids collisions on Windows and macOS.
- The app uses CUDA when available and otherwise loads the network on CPU.

## From photo to prediction

```mermaid
flowchart TD
    A["TrashNet class folders"] --> B["Frozen pretrained ResNet-34"]
    B --> C["Train six-class linear head"]
    C --> D["Save best checkpoint"]
    E["Streamlit upload"] --> F["RGB · resize to 224 × 224"]
    F --> G["Tensor and ImageNet normalization"]
    G --> H["ResNet-34 inference"]
    D --> H
    H --> I["Softmax · six class scores"]
    I --> J["Top label and score chart"]
```

[The predictor](predict_waste.py) always chooses one class. A photo of several items, a composite package or an unfamiliar material can still receive a high score. The model does not determine whether a local recycling service accepts the item.

## Train your own checkpoint

The original project uses [TrashNet](https://github.com/garythung/trashnet). Arrange images in one directory per class under `dataset/`. Keep this order consistent with `CLASS_NAMES` in the predictor.

```text
dataset/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

Back up the existing checkpoint before running `python resnet_train.py`. The script downloads pretrained weights on first use, randomly splits the data into approximately 80% training, 10% validation and 10% testing, freezes the backbone and learns the replacement classification layer.

Training uses early stopping and writes `best_resnet_model.pth`. Record the split and per-class evaluation when comparing checkpoints. A different random split can change the measured accuracy.
