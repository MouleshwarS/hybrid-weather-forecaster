# Hybrid Weather Forecasting Framework

A two-stage hybrid framework for generating realistic, probabilistic forecasts by refining deterministic initial predictions.

In the first stage, a deterministic model generates an initial baseline forecast using historical meteorological data. In the second stage, this baseline is concatenated with the original observed features and passed to a generative diffusion model, which functions as a probabilistic refiner by rectifying the deterministic error and providing the parameters of a Gaussian distribution (mean (`μ`) and log-variance (`log(σ²)`)) for every grid point. The U-Net model functions as the probabilistic refiner and the performance has been compared for `4` different variants of the same — the standard U-Net, residual U-Net, attention U-Net and the CBAM (Convolutional Block Attention Module) U-Net. In general, the hybrid approach significantly improved the performance of all tested deterministic models, with lower RMSE, higher ACC, and the generation of reliable probabilistic forecasts measured by CRPS.

[PyTorch Installation Guide](https://pytorch.org/get-started/locally/)

## Repository Structure

**Target Abbreviations:** `RH` (Relative Humidity) · `Temp` (Temperature) · `TP` (Total Precipitation)

<details>
<summary><b>Click to expand the repository structure</b></summary>

<br>

- `KC_Weather_EDA.ipynb` — Exploratory data analysis of the ERA5 meteorological dataset across the Konkan–Canara coastal domain.
- **`utils/`** — Modular preprocessing (`KC_Data_Preprocessing.py`), feature/target scaling notebooks (`RH`, `TP`, `Temp`), PyTorch model definitions and training utilities (`Baseline_Model_*`, `UNet_Model_*`), and evaluation/plotting modules (`Base_Test.py`, `Test_Plot_Codes.py`).
- **`train/`** — Hybrid model training notebooks organized by deterministic baseline (`elasticnet/`, `gru/`, `lstm/`, `neuralnet/`) across target variables (`RH`, `TP`, `Temp`) and input sequence lengths (`4`-step and `8`-step).
- **`test/`** — Evaluation and diagnostic visualization notebooks organized by target variable (`rh/`, `temp/`, `totalprec/`) and baseline (`elasticnet/`, `gru/`, `lstm/`, `neuralnet/`), benchmarking `Standard`, `Residual`, `Attention`, and `CBAM` U-Net variants across `4`-step and `8`-step horizons.
- **`weather-forecaster-app/`** — Interactive Gradio web application featuring spatial forecast/uncertainty maps and grid-point time-series benchmark tabs (`app.py`, `inference.py`, and `sample_weather_data.ipynb`).
- `requirements.txt` — Python dependencies required to run the preprocessing, training, evaluation pipelines, and interactive web app.
- `LICENSE` — MIT License for the repository.

</details>

## Dataset Description

The dataset has been sourced from ERA5, which is the fifth generation ECMWF reanalysis for the global climate and weather for the past `8` decades, with the data being updated daily with a latency of `5` days. It provides hourly estimates for a large number of atmospheric, ocean-wave and land-surface quantities.

[Dataset Source](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview)

| Attribute | Details |
| :---: | :---: |
| **Data Type** | Gridded |
| **Projection** | Regular latitude-longitude grid |
| **Horizontal Coverage** | Global |
| **Horizontal Resolution** | `0.25° x 0.25°` (atmosphere) <br> `0.5° x 0.5°` (ocean waves) |
| **Temporal Coverage** | `1940` – present |
| **Temporal Resolution** | Hourly |
| **File Format** | GRIB |
| **Update Frequency** | Daily |

For the purpose of this study, a subset of the above dataset has been used, which contains weather data for the coastal regions of Maharashtra, Goa, and Karnataka for the years `2001` to `2025`.

[Preprocessed Subset](https://drive.google.com/file/d/1gjqpWTHyzhBaH1TKQiwoYFczUVhxwDqX/view?usp=sharing)

| Attribute | Description |
| :---: | :---: |
| **Location** | Latitude: `12.00°N` – `19.75°N` <br> Longitude: `72.75°E` – `75.50°E` |
| **Number of Samples** | `14,025,216` |
| **Sampling Rate** | `6` hours |
| **Number of Attributes** | `8` |
| **Input Features** | Weather parameters such as temperature, relative humidity, surface pressure, etc. |
| **Target Variable** | Total precipitation (`tp`) (or) Temperature (`t2m`) (or) Relative humidity (`rh`) |
| **Data Type(s)** | `float64` |

## Performance Metrics

To compare the performance of these models, root mean squared error (RMSE), anomaly correlation coefficient (ACC) and continuous ranked probability score (CRPS) have been used as the performance metrics. The performance is evaluated before refining (using the deterministic model), as well as after refining (using the probabilistic U-Net). For the deterministic models, the forecast is a single point estimate rather than a distribution. In this special case, CRPS simplifies to the mean absolute error (MAE).

## Model Configurations

<table>
  <thead>
    <tr>
      <th align="center">Category</th>
      <th align="center">Model</th>
      <th align="center">Architecture / Core Layers</th>
      <th align="center">Total Parameters</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4" align="center"><b>Baseline Models</b></td>
      <td align="center"><b>Elastic Net</b></td>
      <td align="center">Linear</td>
      <td align="center"><code>4,718,976</code></td>
    </tr>
    <tr>
      <td align="center"><b>Neural Network</b></td>
      <td align="center">Linear → ReLU → Linear</td>
      <td align="center"><code>405,920</code></td>
    </tr>
    <tr>
      <td align="center"><b>LSTM</b></td>
      <td align="center">LSTM → Linear</td>
      <td align="center"><code>204,288</code></td>
    </tr>
    <tr>
      <td align="center"><b>GRU</b></td>
      <td align="center">GRU → Linear</td>
      <td align="center"><code>154,848</code></td>
    </tr>
    <tr>
      <td rowspan="4" align="center"><b>U-Net Models</b></td>
      <td align="center"><b>Standard U-Net</b></td>
      <td align="center">—</td>
      <td align="center"><code>7,703,682</code></td>
    </tr>
    <tr>
      <td align="center"><b>Residual U-Net</b></td>
      <td align="center">—</td>
      <td align="center"><code>8,051,138</code></td>
    </tr>
    <tr>
      <td align="center"><b>Attention U-Net</b></td>
      <td align="center">—</td>
      <td align="center"><code>7,791,275</code></td>
    </tr>
    <tr>
      <td align="center"><b>CBAM U-Net</b></td>
      <td align="center">—</td>
      <td align="center"><code>7,747,594</code></td>
    </tr>
  </tbody>
</table>

<br>

| Hyperparameter | Baseline Models | U-Net Models |
| :---: | :---: | :---: |
| **Optimizer** | AdamW | AdamW |
| **Learning Rate** | `1e-3` | `1e-4` |
| **Weight Decay** | `0` | `0.01` |
| **Scheduler** | ReduceLROnPlateau | ReduceLROnPlateau |
| **Factor** | `0.5` | `0.1` |
| **Patience (Epochs)** | `5` | `3` |

## Pretrained Models & Interactive Web App

1. **Install dependencies:** Install the CUDA-enabled PyTorch build first (see the link above), then install the remaining packages:
   ```bash
   pip install -r requirements.txt
   ```
2. **Download pretrained weights:** Download all four archives (`elasticnet.zip`, `gru.zip`, `lstm.zip`, `neuralnet.zip`) from the [Stage 1 and Stage 2 Models (`v1.0-models`) release](https://github.com/MouleshwarS/hybrid-weather-forecaster/releases/tag/v1.0-models).
3. **Extract weights:** Unzip them into `saved_models/` at the repository root so the directory layout is:
   ```text
   saved_models/
   ├── elasticnet/
   ├── gru/
   ├── lstm/
   └── neuralnet/
   ```
4. **Launch the web app:**
   ```bash
   python weather-forecaster-app/app.py
   ```
   Upload an ERA5 CSV file (or export a lightweight test batch using `weather-forecaster-app/sample_weather_data.ipynb`) inside the app to explore spatial forecast/uncertainty maps and time-series benchmarks.
