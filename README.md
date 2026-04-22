<div align="center">
<img width="1807" height="328" alt="model_testing_preview" src="https://github.com/user-attachments/assets/12bb94f4-ff48-4a40-a7ef-688ac6f4402c" />
</div>
<h1 align="center">Melanoma cancer image classifier</h1>

This CNN model predicts melanoma with 83% accuracy, it is not meant to be an actual medical tool but rather a learning material.

- [link to the dataset](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images?resource=download)

## Build

Extract the archive of the dataset at the root of the project as 
follows:
```
.
├── archive
│   └── melanoma_cancer_dataset
│       ├── test
│       │   ├── benign
│       │   └── malignant
│       └── train
│           ├── benign
│           └── malignant
└── src
```
then enter these commands in your terminal:
```bash
python3 -m venv .venv/
source .venv/bin/activate
pip install -r requirements.txt
python3 src/process_data.py
python3 src/train_model.py
```
## Run
```
python3
>>> from demo_model import apply_model
>>> apply_model(path_to_image.jpg)
```
