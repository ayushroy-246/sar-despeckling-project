# SAR Image Despeckling using Deep Learning

## About the Project

SAR (Synthetic Aperture Radar) images often contain a type of noise called **speckle noise**, which makes image interpretation difficult.

The aim of this project is to reduce speckle noise in SAR images using a deep learning approach. We use a U-Net model and explore self-supervised learning, where the model is trained without requiring clean target images during training.

The project also compares different loss functions and traditional filtering techniques to understand how well they perform in removing speckle noise.

## What Does This Project Include?

- Generation of synthetic Gamma speckle noise.
- A U-Net-based model for image despeckling.
- Self-supervised training using two independently generated noisy versions of the same image.
- Implementation and comparison of three loss functions:
  - Naive Log-MSE
  - Bias-Corrected Log-MSE
  - Gamma Negative Log-Likelihood (NLL)
- Comparison with traditional Lee and Median filters.
- Evaluation using PSNR, SSIM and Bias Ratio.
- A Streamlit application for testing the trained models on uploaded images, including real SAR images.

## Dataset

We use the **BSDS500 dataset** as the source of clean grayscale images.

Since the dataset does not contain SAR images, we generate synthetic multiplicative Gamma speckle noise to simulate the noise commonly found in SAR imagery.

We experiment with two different numbers of looks:

- **L = 1:** Higher speckle intensity.
- **L = 4:** Lower speckle intensity compared to L = 1.

The dataset is divided into training, validation and testing sets. Images are converted to grayscale, normalized and divided into 64 × 64 patches for training.

## How Does the Model Work?

The basic idea is to generate two independent noisy observations from the same clean image.

Let R represent the original clean image and S represent the Gamma speckle noise.

The noisy image can be represented as:

I = R × S

We generate two noisy observations:

I1 = R × S1

I2 = R × S2

Here, S1 and S2 are independent speckle samples.

The first noisy image (I1) is given as input to the U-Net model, while the second noisy image (I2) is used in the loss calculation.

The model learns to estimate the underlying clean image without directly using it as the training target.

We experiment with three different loss functions:

**1. Naive Log-MSE**

This loss directly compares the predicted log image with the logarithm of the second noisy observation. However, it does not account for the bias introduced by taking the logarithm of Gamma-distributed speckle.

**2. Bias-Corrected Log-MSE**

This loss corrects the log-domain bias using the term:

digamma(L) - log(L)

This helps improve the intensity preservation of the reconstructed image.

**3. Gamma Negative Log-Likelihood (NLL)**

Instead of using the log-domain squared error, this loss directly models the Gamma distribution of the speckle noise.

We compare the results of all three approaches to understand their differences.

## Project Structure

```text
SAR-Despeckling/
│
├── app.py
├── config.py
├── data.py
├── download_data.py
├── model.py
├── losses.py
├── baselines.py
├── train.py
├── evaluate.py
├── run_all.py
├── test_losses.py
├── math_notes.md
│
├── checkpoints/
│   ├── naive_L1.pt
│   ├── corrected_L1.pt
│   ├── gamma_L1.pt
│   ├── naive_L4.pt
│   ├── corrected_L4.pt
│   └── gamma_L4.pt
│
├── results/
│   ├── results_L1.csv
│   ├── results_L4.csv
│   ├── results_all.csv
│   └── Other result images and training plots
│
├── notebooks/
│   └── Experiment notebook
│
└── requirements.txt
```

### Description of Important Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit application for image demonstration |
| `config.py` | Contains project settings and hyperparameters |
| `data.py` | Handles dataset loading, preprocessing and speckle generation |
| `model.py` | Defines the U-Net architecture |
| `losses.py` | Implements the three loss functions |
| `baselines.py` | Implements Lee and Median filters |
| `train.py` | Handles model training |
| `evaluate.py` | Calculates evaluation metrics |
| `run_all.py` | Runs the complete training and evaluation pipeline |
| `test_losses.py` | Performs basic checks on the loss functions |
| `math_notes.md` | Contains mathematical explanations used in the project |

## Installation and Setup

First, clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

Create a virtual environment (recommended):

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

A compatible PyTorch installation (CPU or CUDA, depending on your system) is also required.

## Training the Model

To train a model using Gamma NLL for L = 1:

```bash
python train.py --loss gamma --L 1 --epochs 25
```

Similarly, the other loss functions can be used:

```bash
python train.py --loss naive --L 1 --epochs 25

python train.py --loss corrected --L 1 --epochs 25
```

To run the complete experiment for both L = 1 and L = 4:

```bash
python run_all.py --looks 1 4 --epochs 25
```

The training process saves the model checkpoints and training curves. Evaluation results are also saved in the `results/` directory.

## Running the Application

We have also developed a Streamlit application to demonstrate the working of the trained models.

Run the following command:

```bash
streamlit run app.py
```

The application has two demonstration modes:

**1. Synthetic Speckle Demonstration**

- Upload a clean grayscale image.
- Generate synthetic Gamma speckle noise.
- View the original, noisy and despeckled images.
- Compare PSNR and SSIM before and after despeckling.

**2. Real SAR Image Demonstration**

- Upload an already noisy SAR image.
- Select the input representation (Linear Intensity, Amplitude or dB).
- Apply the trained U-Net model.
- Compare the original SAR image with the despeckled output.

The application also displays the mean intensity before and after processing.

For real SAR images, PSNR and SSIM are not calculated because a clean reference image is generally unavailable.

## Experimental Results

We compare the three U-Net models with the noisy input and two traditional filtering methods: Lee Filter (7×7) and Median Filter (5×5).

### Results for L = 1

| Method | PSNR (dB) | SSIM | Bias Ratio |
|---|---:|---:|---:|
| Noisy Input | 7.126 | 0.0699 | 1.0004 |
| U-Net (Naive) | 13.574 | 0.4723 | 0.5468 |
| U-Net (Corrected) | 24.366 | 0.5788 | 0.9876 |
| U-Net (Gamma NLL) | **24.495** | **0.5860** | 0.9976 |
| Lee Filter | 18.537 | 0.3200 | 0.9993 |
| Median Filter | 15.423 | 0.2578 | 0.7025 |

### Results for L = 4

| Method | PSNR (dB) | SSIM | Bias Ratio |
|---|---:|---:|---:|
| Noisy Input | 13.144 | 0.1896 | 1.0001 |
| U-Net (Naive) | 22.614 | 0.6929 | 0.8757 |
| U-Net (Corrected) | 27.043 | 0.7047 | 0.9926 |
| U-Net (Gamma NLL) | **27.104** | **0.7097** | 1.0032 |
| Lee Filter | 23.077 | 0.5064 | 0.9987 |
| Median Filter | 21.419 | 0.4282 | 0.9098 |

### Observations

- The U-Net models perform better than the traditional filters in terms of PSNR and SSIM on our synthetic test data.
- The Naive Log-MSE model shows considerable intensity bias.
- Bias correction improves intensity preservation.
- Gamma NLL gives the best overall PSNR and SSIM among the three U-Net approaches in both experiments.
- As the number of looks increases from 1 to 4, the overall quality of the noisy input improves, and the models achieve better results.

## Technologies Used

- Python
- PyTorch
- NumPy
- SciPy
- Scikit-image
- Matplotlib
- Pandas
- Streamlit
- Pillow
- Rasterio (for GeoTIFF support)

## Limitations

- The models are trained using synthetic Gamma speckle generated from BSDS500 images rather than a dedicated real SAR training dataset.
- The real SAR demonstration is currently qualitative. Its performance has not been quantitatively validated against clean real SAR reference images.
- The results may vary depending on the input image, noise characteristics and number of looks.

## Future Scope

Some possible improvements to this project include:

- Training and testing on larger real SAR datasets.
- Exploring more realistic and spatially correlated speckle noise.
- Improving the model architecture and experimenting with other deep learning approaches.
- Performing quantitative evaluation on real SAR images wherever suitable reference data is available.

## Acknowledgements

We use the BSDS500 dataset for generating synthetic speckle-corrupted images.

We also acknowledge the open-source libraries and frameworks used throughout the project, especially PyTorch and Streamlit.
