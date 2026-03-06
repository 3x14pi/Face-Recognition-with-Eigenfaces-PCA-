# Face Recognition with Eigenfaces (PCA)

Face recognition project based on **PCA (Principal Component Analysis)** and the **Eigenfaces** method (Turk & Pentland), implemented in MATLAB.

## Project Goal

Build a system that:

- learns a compact face representation from a training dataset,
- recognizes a test face by comparing it with trained faces,
- handles realistic scenarios (noise and out-of-database images),
- makes a recognition decision through a distance threshold.

## Problem Overview

Each face image is transformed into a high-dimensional vector.
The core idea is to reduce dimensionality while preserving the most informative variance directions.

In practice:

1. compute a reduced basis (eigenfaces),
2. project training and test images into that space,
3. measure Euclidean distance between test and known faces,
4. choose the nearest match and validate it with a threshold.

## Dataset and Files

- `ORL_FaceDataSet.mat`: main face dataset
- `lena_gray_256.tif`: external image for negative test
- `Codice.m`: main script (full pipeline)
- `trainer.m`: training phase (PCA/eigenfaces)
- `test.m`: recognition phase (distance-based matching)

Files currently present but not used by the main pipeline:

- `cameraman.tif`
- `house.tif`

## Implemented Method

### 1) Training (`trainer.m`)

- select training images,
- vectorize images,
- center data around the mean face,
- build the small matrix:

```math
X = A_c^T A_c
```

- compute SVD of `X` to obtain principal directions,
- build eigenfaces in the original image space,
- robustly normalize and select the first `numEigenfaces`,
- project all training faces in the reduced space.

### 2) Testing (`test.m`)

Given a test face:

- vectorize and center it,
- project it onto the eigenface space,
- compute Euclidean distances to training embeddings,
- select the nearest neighbor (minimum distance).

### 3) Decision Rule (`Codice.m`)

The recognition threshold is estimated automatically from nearest-neighbor distances in the training set:

```math
\text{threshold} = \text{median}(d_{NN}) + 3\,\text{std}(d_{NN})
```

## Included Test Scenarios

1. **Face already present in the database**
2. **Same face with additive noise**
3. **External image (Lena)**

For each scenario, the script shows:

- test image,
- nearest training face,
- minimum distance and recognition decision.

## Fixes and Improvements Applied

During code review, the following issues were fixed:

- corrected PCA ordering using singular values (instead of diagonal entries of eigenvectors),
- robust eigenface normalization with degenerate-component filtering,
- safe handling of the effective number of selectable eigenfaces,
- fixed noisy-image clamping to `[0,1]` (instead of `[0,255]`),
- added consistency checks on dimensions and parameters,
- improved test outputs for clearer interpretation.

## How to Run

1. Open MATLAB in the project folder.
2. Run:

```matlab
run('Codice.m')
```

Note: `trainer.m` and `test.m` are functions, not standalone scripts.

## Main Parameters

In `Codice.m` you can tune:

- `numEigenfaces` (default: `100`)
- `num_img` (number of training images)
- `num_img_test` (test image index)
- `noise` (noise level for test scenario 2)

## Expected Outputs

- console messages with minimum distance, matched index, and decision for all 3 tests,
- figures comparing each test image with the nearest training face.

## Current Limitations

- sensitive to illumination, pose, and alignment changes,
- simple Euclidean metric (no metric learning),
- no automatic cross-validation pipeline,
- classical PCA approach (no deep learning model).

## Possible Extensions

- quantitative evaluation on multiple train/test splits,
- automatic tuning of `numEigenfaces` and threshold,
- comparison with alternative metrics (cosine, Mahalanobis),
- include additional out-of-database tests (`cameraman`, `house`),
- compare with modern deep embedding approaches (CNN-based).

## Author

Antonio Ferri
