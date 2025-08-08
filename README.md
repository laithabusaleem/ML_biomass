## Image Detector (HSV + RandomForest)

A simple, fast image classification project that uses mean HSV color features and a Random Forest classifier. It supports:

- **Training** from a folder dataset (one subfolder per class)
- **Predicting** a single image on the command line
- **Webcam** live classification overlay (press `q` to quit)

### Project structure

```
image_detector/
  cli.py        # CLI entry points (train, predict, webcam)
  config.py     # Defaults and helpers for labels and artifacts
  data.py       # Data loading + HSV feature extraction
  model.py      # Train / save / load the RandomForest model
  predict.py    # Predict helper for a single image file
  webcam.py     # Live webcam loop using the trained model
artifacts/      # Saved models and metadata live here
```

### Installation

1) Python 3.9+ recommended
2) Install dependencies:

```bash
pip install -r requirements.txt
```

On Windows, if the webcam does not open, try adding the DirectShow flag is already used via OpenCV.

### Dataset layout

Expected layout: one subfolder per class, images inside each folder. Example:

```
path/to/dataset/
  biomass/
    img001.jpg
    ...
  other_waste/
    img010.jpg
    ...
  nothing/
    img123.jpg
```

You can either use the default label mapping `{biomass: 0, other_waste: 1, nothing: 2}` or infer labels automatically from subfolders.

### Usage

All commands are invoked through the module entry:

```bash
python -m image_detector.cli <command> [options]
```

#### Train

```bash
python -m image_detector.cli train "C:/Users/USER/Downloads/AI images" --use-default-labels -o artifacts
```

Or infer labels from folders:

```bash
python -m image_detector.cli train "C:/path/to/dataset" --infer-labels -o artifacts
```

This will print a classification report and save the model and metadata into `artifacts/`.

#### Predict a single image

```bash
python -m image_detector.cli predict artifacts "C:/path/to/image.jpg"
```

#### Live webcam

```bash
python -m image_detector.cli webcam artifacts
```

Press `q` to quit the window.

### Notes

- Features are the mean HSV values of the image/frame. This makes the model simple and very fast, but accuracy depends on color separation between classes.
- Consider upgrading features (e.g., color histograms, texture) for more challenging datasets.

### License

MIT


