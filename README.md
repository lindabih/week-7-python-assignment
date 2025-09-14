# week-7-python-assignment
wk 7 python assignment
# Analyzing Data with Pandas and Visualizing Results with Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    print("🔎 Loading Dataset...")

    try:
        # Load Iris dataset from sklearn
        iris = load_iris(as_frame=True)
        df = iris.frame
        df['species'] = df['target'].map(dict(enumerate(iris.target_names)))

        print("✅ Dataset loaded successfully!\n")

        # -------------------------
        # Task 1: Explore the Dataset
        # -------------------------
        print("📊 First 5 rows of dataset:")
        print(df.head(), "\n")

        print("🧾 Data types and null values:")
        print(df.info(), "\n")

        print("🔧 Missing values per column:")
        print(df.isnull().sum(), "\n")

        # (No missing values in Iris dataset, but if there were...)
        # df = df.dropna()  # or df.fillna(method='ffill')

        # -------------------------
        # Task 2: Basic Data Analysis
        # -------------------------
        print("📈 Basic Statistics:")
        print(df.describe(), "\n")

        print("📌 Group by species (mean values):")
        grouped = df.groupby("species").mean(numeric_only=True)
        print(grouped, "\n")

        # -------------------------
        # Task 3: Data Visualization
        # -------------------------
        print("📊 Generating Visualizations...")

        # 1. Line chart - mean sepal length per species
        grouped["sepal length (cm)"].plot(kind="line", marker="o")
        plt.title("Mean Sepal Length by Species")
        plt.xlabel("Species")
        plt.ylabel("Sepal Length (cm)")
        plt.xticks(range(len(grouped.index)), grouped.index)
        plt.grid(True)
        plt.show()

        # 2. Bar chart - average petal length per species
        grouped["petal length (cm)"].plot(kind="bar", color=["green", "blue", "orange"])
        plt.title("Average Petal Length by Species")
        plt.xlabel("Species")
        plt.ylabel("Petal Length (cm)")
        plt.show()

        # 3. Histogram - distribution of sepal width
        df["sepal width (cm)"].plot(kind="hist", bins=15, color="skyblue", edgecolor="black")
        plt.title("Distribution of Sepal Width")
        plt.xlabel("Sepal Width (cm)")
        plt.ylabel("Frequency")
        plt.show()

        # 4. Scatter plot - sepal length vs petal length
        sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species")
        plt.title("Sepal Length vs Petal Length")
        plt.show()

        print("\n✅ Analysis complete. Plots generated successfully!")

    except FileNotFoundError:
        print("❌ Error: Dataset file not found.")
    except Exception as e:
        print(f"❌ An error occurred: {e}")


if __name__ == "__main__":
    main()

