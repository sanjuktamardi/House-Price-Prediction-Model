import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# read the csv
df = pd.read_csv("USA_Housing.csv", encoding = 'utf-8', delimiter=",")
# print(df.head)

# cleaning the data
# print(df.isnull().sum())


# droping the adress column (not useful for model)
df = df.drop(['Address'],  axis=1)
# print(df.columns)

# check for any duplicate items 
# print(df.duplicated().sum())

# checking the datatypes
print(df.dtypes)

# separate the feature(X) and target(y)
X = df.drop(['Price'], axis=1)
y = df['Price']

# spliting into  training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# traning the model by linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# making the predictions 
y_pred = model.predict(X_test)

# evaluating the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("mean absolute error :", mae)
print("mean squared error :", mse)
print("root mean squared error :", rmse)

# predicting the price of a new house
new_house = pd.DataFrame({
    'Avg. Area Income': [65000],
    'Avg. Area House Age': [5],
    'Avg. Area Number of Rooms': [7],
    'Avg. Area Number of Bedrooms': [3],
    'Area Population': [20000]
})

predicted_price = model.predict(new_house)
print("Predicted price for the new house:", predicted_price[0])