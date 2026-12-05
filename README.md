# Chicago Crime Analysis

## Overview

This project explores reported crime incidents in Chicago using exploratory data analysis (EDA) and an Artificial Neural Network (ANN). It examines temporal, geographical and contextual patterns and classifies recorded incidents as violent (1) or non-violent (0) using a project-defined mapping of crime categories.

## Dataset

Data is retrieved directly from the [Chicago Data Portal](https://data.cityofchicago.org/resource/ijzp-q8t2.csv) using its public CSV API. The notebook requests up to 400,000 records and retains 398,274 records after cleaning. The initial preprocessing stage produces 474 input features. Raw data is not distributed with this repository; the live API may return different records on subsequent runs.

## Methodology

- Inspect the dataset, remove unnecessary identifiers and handle missing values.
- Construct the binary target from `primary_type` and extract year, month, day, weekday and hour from timestamps.
- Encode categorical features using one-hot encoding and scale numerical features using `StandardScaler`.
- Explore crime categories, location types, temporal distributions, police districts, geographical coordinates and numerical correlations.
- Train a TensorFlow/Keras ANN with two ReLU hidden layers (128 and 64 units), dropout (0.3), a sigmoid output, Adam optimization, binary cross-entropy and early stopping.
- Investigate unusually high initial validation accuracy, remove the potentially leaking `description` feature, retrain and evaluate using a classification report, confusion matrix and ROC-AUC.

## Key Findings

- Theft, battery and criminal damage were the most frequent crime categories in the displayed sample.
- Streets, apartments and residences were the most frequently recorded location types.
- Midnight had the highest recorded hourly incident count, while violent incident counts increased toward the weekend.
- October had the highest recorded monthly count in the displayed sample; this does not establish a seasonal trend.
- Removing the crime description feature reduced apparent model performance, highlighting the importance of leakage checks.

## Model Results

The revised model produced the following recorded test results on 79,655 samples:

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Non-violent (0) | 0.81 | 0.88 | 0.84 | 54,906 |
| Violent (1) | 0.67 | 0.54 | 0.60 | 24,749 |
| Weighted average | 0.77 | 0.77 | 0.77 | 79,655 |

**Test accuracy:** 77%  
**ROC-AUC:** 0.7902

## Technologies

Python, Google Colab, Pandas, Scikit-learn, Matplotlib, Seaborn, TensorFlow/Keras.

## Getting Started

1. Download `chicago_crime_analysis.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Install dependencies from `requirements.txt` if they are not already available in the runtime.
4. Run the notebook cells in order with an internet connection to retrieve the data.

## Limitations

The reported results are from the recorded notebook run. Preprocessing is fitted before the train-test split in the current implementation; fitting only on training data is needed for a stricter evaluation. Arrest status may not be available at initial reporting time. The target is a project-defined label, and the API sample is not established as representative of all Chicago crime incidents. The revised model's violent-class recall is 54%, limiting its suitability for operational decisions. This project is intended for educational and portfolio purposes, not law enforcement deployment.

## Data Source

City of Chicago — Chicago Data Portal, Crimes - 2001 to Present. Consult the [portal](https://data.cityofchicago.org/) for applicable data-use terms.
