import numpy as np, pandas as pd
def build(df):
    d = df.copy()
    d = d.drop(columns=[c for c in ['CustomerId', 'Surname', 'Year'] if c in d.columns])
    d['BalanceSalaryRatio'] = d.Balance / d.EstimatedSalary
    d['ProductDensity'] = d.NumOfProducts / (d.Tenure + 1)
    d['Engagement_Products'] = d.IsActiveMember * d.NumOfProducts
    d['Age_Tenure'] = d.Age * d.Tenure
    d['TenureAgeRatio'] = d.Tenure / d.Age
    d['Geography'] = pd.Categorical(d.Geography, ['France', 'Germany', 'Spain'])
    d['Gender'] = pd.Categorical(d.Gender, ['Female', 'Male'])
    d = pd.get_dummies(d, columns=['Geography', 'Gender'], drop_first=False).astype({'Geography_France': int, 'Geography_Germany': int, 'Geography_Spain': int, 'Gender_Female': int, 'Gender_Male': int})
    return d
