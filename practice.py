"""
Day 88: Lag Features and Rolling Windows
100 Days of Machine Learning - original practice code by Pururaj Chauhan.
Reference fork: https://github.com/Pururajchauhan/100-days-of-machine-learning
(original course material belongs to its original author; this code is my own)
"""

import numpy as np
import pandas as pd

df = pd.DataFrame({
    "age": [25, None, 31, 47, None, 29, 52, 38],
    "city": ["Delhi", "Pune", "Delhi", "Mumbai", "Pune", "Delhi", "Mumbai", "Pune"],
    "salary": [50000, 62000, 58000, 90000, 54000, 61000, 98000, 70000],
})

# Impute missing age with the median (robust to outliers).
df["age"] = df["age"].fillna(df["age"].median())
# One-hot encode city, standardise salary.
encoded = pd.get_dummies(df, columns=["city"], dtype=int)
encoded["salary_scaled"] = ((encoded["salary"] - encoded["salary"].mean())
                            / encoded["salary"].std(ddof=0)).round(3)

print("Topic: Lag Features and Rolling Windows")
print(encoded)
print("\nScaled salary mean/std:",
      round(encoded["salary_scaled"].mean(), 3),
      round(encoded["salary_scaled"].std(ddof=0), 3))
