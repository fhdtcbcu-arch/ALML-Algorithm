import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
df = pd.read_csv("C:\\Users\\ELCOT\\Downloads\\\customer_spending.csv")
df.columns = df.columns.str.strip()
x = df[['Age', 'Spending']]
kmeans = KMeans(n_clusters=2, random_state=0)
df['cluster'] = kmeans.fit_predict(x)
du = df.groupby('cluster')['Spending'].mean()
highC = du.idxmax()
df['spend_label'] = df['cluster'].apply(lambda x: "High Spender" if x == highC else "Low Spender")
print(df[['Customer', 'Age', 'Spending', 'spend_label']].head()) 
plt.scatter(df[df['spend_label'] == "High Spender"]['Age'],
            df[df['spend_label'] == "High Spender"]['Spending'],
            label="High Spender")
plt.scatter(df[df['spend_label'] == "Low Spender"]['Age'],
            df[df['spend_label'] == "Low Spender"]['Spending'],
            label="Low Spender")
plt.xlabel("Age")
plt.ylabel("Spending")
plt.title("Customer Segmentation")
plt.legend()
plt.show()
