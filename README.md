# Iowa House Predictions

A machine learning project for predicting residential house sale prices in Ames, Iowa, using property features such as lot size, construction year, living area, and overall quality.

## Overview

This repository explores the Ames Housing dataset to clean data, engineer relevant features, train regression models, and estimate sale prices (`SalePrice`).

## Repository Structure

```text
Iowa-house-predictions/
├── [data/ or train.csv, test.csv]   # Dataset files (if included locally)
├── [notebooks/ or *.ipynb]          # Exploratory data analysis, preprocessing, and modeling
├── [src/ or *.py]                   # Reusable training, preprocessing, or inference scripts
├── [requirements.txt]               # Python dependencies
└── README.md
```

## Dataset
Based on the Ames Housing Dataset (commonly used in the Kaggle House Prices: Advanced Regression Techniques challenge), which describes residential properties across dozens of numeric and categorical features—including lot area, neighborhood, building type, square footage, and build/remodel dates.


## Setup & Installation
Clone the repository:
```
git clone [https://github.com/NivedhGovil/Iowa-house-predictions.git](https://github.com/NivedhGovil/Iowa-house-predictions.git)
cd Iowa-house-predictions
```
Create and activate a virtual environment:
```
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```
Install dependencies:
```
pip install -r requirements.txt
```

## License:
MIT License


## Credits: 

Kaggle. https://www.kaggle.com/competitions/home-data-for-ml-course/data
