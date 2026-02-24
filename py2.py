import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
df=pd.read_csv("C:\\Users\\ELCOT\\Downloads\\house_price_dataset.csv")
x=df[['Area_sqft']]
y=df['House_Price']
model=LinearRegression()
model.fit(x,y)
sqft=float(input("enter a house area in square feet:"))
new_area=pd.DataFrame({'Area_sqft':[sqft]})
Predicted_price=model.predict(new_area)
print("Predicted price for 1200sqft house:",round(Predicted_price[0],2))
x_line = pd.DataFrame({'Area_sqft': np.linspace(x['Area_sqft'].min(),x['Area_sqft'].max(), 100)})
y_line=model.predict(x_line)
plt.scatter(x['Area_sqft'],y,label="Actual Prices")
plt.plot(x_line['Area_sqft'],y_line,label="Regression Line")
plt.scatter(1200,Predicted_price,marker='x',s=100,label="Prediction")
plt.xlabel("Area(sqft)")
plt.ylabel("House price")
plt.title("House Price Prediction")
plt.legend()
plt.show()
