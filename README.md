# Brain_tumor_detection
A concise implementation for multi-class brain tumor detection using convolutional neural networks.

## Description
Provides end-to-end scripts to preprocess images, train a classifier on labeled MRI scans, and run predictions on new images.

## Dataset
Organized into Training/ and Testing/ with four classes:
- glioma_tumor
- meningioma_tumor
- pituitary_tumor
- no_tumor

## Quick start
1. Create and activate a Python virtual environment.
2. Install dependencies:
    - pip install -r requirements.txt
    - or pip install tensorflow keras numpy opencv-python scikit-learn matplotlib
3. Preprocess data (if needed):
    - python Scripts/preprocess.py
4. Train a model:
    - python Scripts/training.py
5. Run inference:
    - python Scripts/predict.py --image path/to/image.jpg

## Repository layout

BRAIN_TUMOR_MULTICLASS/ — top-level project directory

- data/  
    - Training/ — labeled training images (glioma_tumor, meningioma_tumor, pituitary_tumor, no_tumor)  
    - Testing/ — labeled test images
- Scripts/  
    - preprocess.py — data cleaning/cropping/generator utilities  
    - training.py — model training and fine-tuning  
    - predict.py — inference on new images  
    - __init__.py
- models/ — saved .keras model files (auto-created)
- requirements.txt — Python dependencies
- README.md — project overview and instructions
- venv/ — local virtual environment (should be gitignored)
BRAIN_TUMOR_MULTICLASS/
│
├── data/
│   ├── Training/
│   │   ├── glioma_tumor/
│   │   ├── meningioma_tumor/
│   │   ├── no_tumor/
│   │   └── pituitary_tumor/
│   │
│   └── Testing/
│       ├── glioma_tumor/
│       ├── meningioma_tumor/
│       ├── no_tumor/
│       └── pituitary_tumor/
│
├── Scripts/
│   ├── __init__.py
│   ├── preprocess.py      # cleaning, cropping, generators
│   ├── training.py        # model training / fine-tuning
│   └── predict.py         # inference on new images
│
├── models/                # saved .keras models (auto-created)
│
├── README.md
├── requirements.txt
└── venv/                  # virtual environment (ignored in git)


## Tips
- Use GPU-enabled TensorFlow for faster training.
- Monitor training with saved checkpoints and validation metrics.

## Maintainer
dhruv-dekate (see repository for contact and contribution guidelines)