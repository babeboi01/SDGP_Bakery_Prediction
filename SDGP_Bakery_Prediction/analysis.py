import pandas as pd
import os


# Create folder for cleaned files
os.makedirs("cleaned_data", exist_ok=True)


# Read CSV files
coffee = pd.read_csv("data/Pink CoffeeSales March - Oct 2025.csv")
croissant = pd.read_csv("data/Pink CroissantSales March - Oct 2025.csv")

# Show first 5 rows
print("\nCoffee Data")
print(coffee.head())

print("\nCroissant Data")
print(croissant.head())

# Show column names
print("\nCoffee Columns")
print(coffee.columns)

print("\nCroissant Columns")
print(croissant.columns)

# Remove unwanted columns
coffee = coffee.loc[:, ~coffee.columns.str.contains("^Unnamed")]

croissant = croissant.loc[:, ~croissant.columns.str.contains("^Unnamed")]

# Remove duplicate rows
coffee.drop_duplicates(inplace=True)
croissant.drop_duplicates(inplace=True)

# Remove missing values
coffee.dropna(inplace=True)
croissant.dropna(inplace=True)

# Convert Date column
coffee["Date"] = pd.to_datetime(
    coffee["Date"],
    dayfirst=True,
    errors="coerce"
)

croissant["Date"] = pd.to_datetime(
    croissant["Date"],
    dayfirst=True,
    errors="coerce"
)

# Convert Number Sold to integer
# Convert every sales column except Date to numeric
sales_columns = coffee.columns.drop("Date")

for column in sales_columns:
    coffee[column] = pd.to_numeric(
        coffee[column],
        errors="coerce"
    )

croissant["Number Sold"] = pd.to_numeric(
    croissant["Number Sold"],
    errors="coerce"
)

coffee.dropna(inplace=True)
croissant.dropna(inplace=True)

croissant["Number Sold"] = croissant["Number Sold"].astype(int)

# Display information
print("\nCoffee Info")
print(coffee.info())

print("\nCroissant Info")
print(croissant.info())

# Missing Values
print("\nCoffee Missing Values")
print(coffee.isnull().sum())

print("\nCroissant Missing Values")
print(croissant.isnull().sum())

# Basic Statistics
print("\nCoffee Statistics")
print(coffee.describe())

print("\nCroissant Statistics")
print(croissant.describe())

# Highest Selling Day
print("\nHighest Sales for Each Coffee")

print(coffee.drop(columns="Date").max())

highest_croissant = croissant.loc[croissant["Number Sold"].idxmax()]

print("\nHighest Coffee Sale")

print("\nHighest Croissant Sale")
print(highest_croissant)


# Save Cleaned Files

coffee.to_csv(
    "cleaned_data/Cleaned_Coffee.csv",
    index=False
)

croissant.to_csv(
    "cleaned_data/Cleaned_Croissant.csv",
    index=False
)

print("\nData cleaning completed successfully!")