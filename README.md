# Iris Supervised Learning

This repository is a beginner-friendly supervised machine learning project built with the Iris dataset.
The goal is to predict the flower species from four input features:

- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`

The project uses:

- `pandas` for loading and exploring data
- `matplotlib` for a simple visualization
- `scikit-learn` for training and evaluating classification models

## Project goal

This project helps you practice the full beginner ML workflow:

1. Load a dataset into a pandas DataFrame
2. Explore rows, columns, class counts, and summary statistics
3. Visualize part of the dataset with a scatter plot
4. Split the data into training and testing sets
5. Train supervised learning models
6. Compare model performance
7. Predict the species of a new flower sample from terminal input

## Project structure

```text
Ml1/
|-- data/
|   `-- iris.csv
|-- outputs/
|   `-- iris_scatter.png
|-- src/
|   |-- explore_data.py
|   `-- train_model.py
|-- README.md
`-- requirements.txt
```

## Models used

- `DecisionTreeClassifier`
- `KNeighborsClassifier`

The script compares both models using:

- accuracy
- classification report
- confusion matrix

## Setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

## How to run

Explore the dataset:

```powershell
python src/explore_data.py
```

This script prints:

- the first rows
- dataset shape
- column names
- class counts
- summary statistics

It also saves a scatter plot image to:

```text
outputs/iris_scatter.png
```

Train and evaluate the models:

```powershell
python src/train_model.py
```

This script:

- splits the dataset into training and testing sets
- trains Decision Tree and KNN models
- compares their accuracy
- prints a classification report
- prints a confusion matrix
- asks the user to enter flower measurements from the terminal
- predicts the flower species

## Example learning outcomes

By working through this project, you learn:

- how supervised learning works
- the difference between features and target labels
- how classification models are trained
- how to evaluate models with accuracy and confusion matrices
- how to use a trained model for a real prediction
