from json import encoder

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer,KNNImputer
from sklearn.preprocessing import OneHotEncoder


data = [
    ["Ali", 23, 88],
    ["Sara", np.nan, 92],
    ["Omar", 25, 79],
    ["Mona", 22, 30],
    ["Hassan", 24, np.nan],
    ["Nour", 30, 50],
    ["Youssef", 23, np.nan],
    ["Salma", 22, np.nan],
    ["Karim", 26, 73],
    ["Laila", np.nan, 89],
    ["mohammed", 27, 40],
    ["Aya", 20, np.nan],
    ["Tarek", 20, np.nan],
    ["momen", 23, 87],
    ["Mostafa", 25, np.nan]
]
df = pd.DataFrame(data,columns=["name","age","grade"])
missing_ratio = df.isnull().mean() * 100
print(missing_ratio)

for col in df.columns:
    ratio = missing_ratio[col]

    if ratio == 0:
        continue

    if ratio <= 5:
        df.dropna(subset=[col],inplace=True)
        print(f"Column '{col}': Dropped rows (<5%)")
    elif ratio <= 30:
        if df[col].dtype in ["int64","float64"]:
            simpleImputer = SimpleImputer(strategy="median")
            df[[col]] = simpleImputer.fit_transform(df[[col]])
            print(f"Column '{col}': SimpleImputer median (5:30 %)")
        else:
            simpleImputer = SimpleImputer(strategy="most_frequent",missing_values="")
            df[[col]] = simpleImputer.fit_transform(df[[col]])
            print(f"Column '{col}': SimpleImputer most_frequent (5:30 %)")
    elif ratio <= 50:
        if df[col].dtype in ["int64","float64"]:
            Imputer = KNNImputer(weights="uniform",missing_values=np.nan,n_neighbors=3)
            df[[col]] = Imputer.fit_transform(df[[col]])
            print(f"Column '{col}': KNNImputer (30:50 %)")
        else:
            simpleImputer = SimpleImputer(strategy="most_frequent",missing_values="")
            df[[col]] = simpleImputer.fit_transform(df[[col]])
            print(f"Column '{col}': SimpleImputer most_frequent (30:50 %)")
    else:
        df.drop(columns=[col],inplace=True)
        print(f"Column '{col}': droped (apove 50 %)")
df.info()

conditions = [
    (df['grade'] >= 90),
    (df['grade'] >= 80) & (df['grade'] < 90),
    (df['grade'] >= 70) & (df['grade'] < 80),
    (df['grade'] >= 50) & (df['grade'] < 70),
    (df['grade'] < 50)
]
choices = ['Excellent', 'Very Good', 'Good', 'Pass', 'Fail']
df['degree'] = np.select(conditions, choices, default='Unknown')


encoder = OneHotEncoder(sparse_output=False)
encoded_data = encoder.fit_transform(df[["degree"]])
encoded_df = pd.DataFrame(encoded_data, columns=encoder.get_feature_names_out(['degree']))
df = pd.concat([df, encoded_df], axis=1).drop(columns=['degree'])

print(df)
