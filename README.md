# Beginner Machine Learning Project

This project is a simple first machine learning example using:

- `pandas` for data handling
- `scikit-learn` for model training
- the Iris dataset for classification

We will predict the flower species from four measurements:

- sepal length
- sepal width
- petal length
- petal width

## Project structure

```text
Ml1/
|-- data/
|   `-- iris.csv
|-- src/
|   |-- explore_data.py
|   `-- train_model.py
`-- requirements.txt
```

## Step-by-step learning path

1. Explore the dataset
2. Understand features and target
3. Split data into train and test sets
4. Train a model
5. Evaluate the model

## How to run

Run data exploration:

```powershell
python src/explore_data.py
```

Run model training:

```powershell
python src/train_model.py
```

## What you should learn from this project

- how a dataset looks in a pandas DataFrame
- what features and labels mean
- why we split data into training and testing sets
- how a classifier is trained
- how to measure accuracy
