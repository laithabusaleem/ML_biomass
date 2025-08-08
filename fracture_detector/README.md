## Fracture Detector (Deep Learning)

Automated classification of bone fracture severity from medical images using TensorFlow/Keras with EfficientNet.

### Goals
- Classify severity: `no_fracture`, `minor_fracture`, `moderate_fracture`, `severe_fracture`
- Optional: detect body part (e.g., `arm`, `leg`, `rib`, `back`) when dataset is structured as `<body_part>/<severity>/...`
- Output top-1 prediction with confidence

### Dataset layout

Single-task (severity only):
```
data/
  no_fracture/
  minor_fracture/
  moderate_fracture/
  severe_fracture/
```

Multi-task (body part + severity):
```
data/
  arm/
    no_fracture/
    minor_fracture/
    moderate_fracture/
    severe_fracture/
  leg/
    ...
  rib/
    ...
```

Images can be standard formats (JPG/PNG/TIFF/BMP) or DICOM (`.dcm`).

### Install

```bash
pip install -r requirements.txt
```

On Windows/CPU, TensorFlow will install the CPU build; GPU support requires additional setup.

### Train

Single-task (severity only):
```bash
python -m fracture_detector.train data\ --output fracture_artifacts --epochs 15 --batch-size 32 --image-size 224 224
```

Multi-task (body part + severity):
```bash
python -m fracture_detector.train data\ --output fracture_artifacts --epochs 15 --batch-size 32 --image-size 224 224 --multitask
```

Artifacts:
- `model.keras`: Saved model
- `metadata.json`: Class names and flags
- `severity_report.txt`, `severity_confusion_matrix.csv`
- `body_part_report.txt`, `body_part_confusion_matrix.csv` (if multi-task)

### Predict a single image

```bash
python -m fracture_detector.predict fracture_artifacts "path/to/image.jpg"
```

Or with DICOM:
```bash
python -m fracture_detector.predict fracture_artifacts "path/to/image.dcm"
```

Example output:
```
Body part: arm (conf: 0.87)
Fracture severity: moderate_fracture (conf: 0.91)
```

### Notes
- Uses EfficientNetB0 with transfer learning. You can make the backbone trainable for fine-tuning.
- Augmentations: random flips, brightness/contrast/saturation jitter.
- For clinical use, ensure proper validation, bias checks, and regulatory compliance.

### License
MIT


