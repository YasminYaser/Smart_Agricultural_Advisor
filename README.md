# Smart Agricultural Advisor

A small machine-learning web app that recommends the best crop for a field and estimates the expected yield, based on soil, weather and water inputs.

**Desktop:** the form is on the left and the result appears on the right.

<p align="center"><img src="docs/screenshot-desktop.png" alt="Desktop layout" width="95%"></p>

**Phone:** the same page in a single column. The result appears at the top after pressing the button.

<p align="center">
  <img src="docs/screenshot-form-filled.png" alt="Input form on a phone" width="260">
  &nbsp;&nbsp;
  <img src="docs/screenshot-result.png" alt="Recommendation result on a phone" width="260">
</p>

## Overview

Choosing a crop depends on soil nutrients, acidity, temperature, humidity, the season and the water source. The app takes these readings and returns:

- the **recommended crop**, with the top 3 candidates and a confidence score for each
- an **estimated yield** in tonnes per hectare, shown against the range seen in the training data
- a short note on **why** the crop fits (which inputs fall in that crop's typical range)

The app is a Streamlit page with a responsive layout: two columns on a laptop and a single column on a phone.

## UI design (Figma)

The interface was designed first in Figma for an iPhone 13 mini screen. The frames below are the mockup: they use placeholder numbers and slightly different field ranges. The app itself uses the real value ranges from the datasets and shows real model output.

Figma file: [Smart Farm App](https://www.figma.com/design/oUtBdbkmRhP48lbWFfbiUk/Smart-Farm-App?node-id=140-1377)

<p align="center">
  <img src="docs/figma/1-empty.png" alt="Empty form" width="150">
  <img src="docs/figma/2-filled.png" alt="Filled form" width="150">
  <img src="docs/figma/3-error.png" alt="Validation error" width="150">
  <img src="docs/figma/4-soil-type.png" alt="Soil type picker" width="150">
  <img src="docs/figma/5-result.png" alt="Result screen" width="150">
</p>

## Models

| Task | Model | Inputs | Result on held-out data |
|------|-------|--------|-------------------------|
| Crop recommendation | Random Forest (200 trees, depth 20) | Season, water source, soil type, pH, temperature, humidity, N, P, K | 98.47% accuracy, 57 crops |
| Yield estimation | XGBoost Regressor (learning rate 0.3, 50 trees) | Fertilizer, temperature, N, P, K | R² 98.8%, mean absolute error 0.14 t/ha |

Both models are trained in `Smart_Agricultural_Advisor.ipynb`, which also compares Logistic Regression, Random Forest and XGBoost with cross-validation and grid search. `train.py` repeats the final training steps from the notebook and saves the models used by the app.

### Datasets (`data/`)

| File | Rows | Used for |
|------|------|----------|
| `Crop recommendation dataset.csv` | 57,000 | Crop recommendation |
| `Crop Yiled with Soil and Weather.csv` | 2,596 (2,585 after removing duplicates) | Yield estimation (the target column is spelled `yeild` in the file, as in the original data) |

### Things to know

- The yield model is independent of the crop model. It estimates yield from fertilizer, temperature, N, P and K only, and does not depend on which crop is recommended.
- The yield dataset covers a narrow range (for example N from about 58 to 80). When the inputs fall outside it, the app shows a warning and the yield is a rough guide only.
- Fertilizer is optional. If left empty, the dataset average (66.5) is used for the yield estimate.

## Project structure

```
app.py                                   Streamlit app
train.py                                 Trains both models and writes models/
crop_map.py                              Crop name clean-up used by the notebook and train.py
Smart_Agricultural_Advisor.ipynb         Full analysis and model comparison
data/                                    The two CSV datasets
models/                                  Trained models and dropdown options
docs/                                    App screenshots and the Figma design frames
requirements.txt                         Python dependencies
.streamlit/config.toml                   Streamlit theme
```

## Run locally

Requires Python 3.10 or newer.

```bash
git clone https://github.com/YasminYaser/Smart_Agricultural_Advisor.git
cd Smart_Agricultural_Advisor
pip install -r requirements.txt
streamlit run app.py
```

The trained models are included. To retrain them from the CSV files:

```bash
python train.py
```

## Tech stack

Python, Streamlit, scikit-learn, XGBoost, pandas, joblib.

## Team

- Yasmin Yaser Mohammed
- Mirna Magdy Fawaid
- Menna Khaled Abu Rizqa
- Nader Yaser
- Nour Abu Deif
