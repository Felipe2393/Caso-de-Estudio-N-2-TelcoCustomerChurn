import pandas as pd

class DataAnalyzer:

    def __init__(self, df):
        self.df = df

    def dataset_info(self):
        return self.df.info()

    def missing_values(self):
        return self.df.isnull().sum()

    def classify_variables(self):
        num = self.df.select_dtypes(include=['int64','float64']).columns.tolist()
        cat = self.df.select_dtypes(include=['object']).columns.tolist()
        return num, cat

    def descriptive_stats(self):
        return self.df.describe()

    def churn_rate(self):
        return self.df['Churn'].value_counts(normalize=True) * 100