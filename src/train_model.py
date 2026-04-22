from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "iris.csv"


def get_new_flower_sample(feature_columns: list[str]) -> pd.DataFrame:
    print("Enter a new flower sample to predict its species.")
    values = []

    for column in feature_columns:
        while True:
            user_input = input(f"{column}: ")
            try:
                value = float(user_input)
            except ValueError:
                print("Please enter a valid number.")
                continue

            values.append(value)
            break

    return pd.DataFrame([values], columns=feature_columns)


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    feature_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    target_column = "species"

    X = df[feature_columns]
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    decision_tree_model = DecisionTreeClassifier(random_state=42)
    decision_tree_model.fit(X_train, y_train)

    decision_tree_predictions = decision_tree_model.predict(X_test)
    decision_tree_accuracy = accuracy_score(y_test, decision_tree_predictions)
    decision_tree_report = classification_report(y_test, decision_tree_predictions)
    decision_tree_matrix = confusion_matrix(y_test, decision_tree_predictions)

    knn_model = KNeighborsClassifier()
    knn_model.fit(X_train, y_train)

    knn_predictions = knn_model.predict(X_test)
    knn_accuracy = accuracy_score(y_test, knn_predictions)
    knn_report = classification_report(y_test, knn_predictions)
    knn_matrix = confusion_matrix(y_test, knn_predictions)
    new_flower = get_new_flower_sample(feature_columns)
    predicted_species = knn_model.predict(new_flower)[0]

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print()

    print(f"Decision Tree Accuracy: {decision_tree_accuracy:.2f}")
    print(f"KNN Accuracy: {knn_accuracy:.2f}")
    print()

    if decision_tree_accuracy > knn_accuracy:
        print("Decision Tree performed better.")
    elif knn_accuracy > decision_tree_accuracy:
        print("KNN performed better.")
    else:
        print("Both models performed the same.")
    print()

    print("Decision Tree classification report:")
    print(decision_tree_report)
    print("Decision Tree confusion matrix:")
    print(decision_tree_matrix)
    print()

    print("KNN classification report:")
    print(knn_report)
    print("KNN confusion matrix:")
    print(knn_matrix)
    print()

    print("New flower sample:")
    print(new_flower.to_string(index=False))
    print(f"Predicted species: {predicted_species}")


if __name__ == "__main__":
    main()
