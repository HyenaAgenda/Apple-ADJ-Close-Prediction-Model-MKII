# This code is for training a neural network regression model to predict 
# Apple's adjusted closing stock price based on historical stock data.
# It includes data loading, preprocessing, model definition, training, evaluation,
# and saving the trained model along with data scalers.
# Deffo dont use this for IRL trading, i wouldnt trust it that much :)
#-------------------------------------------------------
#                 Import Libraries
#-------------------------------------------------------

import os
from pathlib import Path
import pickle
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

#-------------------------------------------------------
#         Set Random Seed & Any other Variables
#-------------------------------------------------------


torch.manual_seed(42)

#-------------------------------------------------------
#                 Define the Model
#-------------------------------------------------------


class NN_Regression(nn.Module):
    def __init__(self):
        super(NN_Regression, self).__init__()
        self.layer1 = nn.Linear(5,64)
        self.layer2 = nn.Linear(64,32)
        self.layer3 = nn.Linear(32,16)
        self.layer4 = nn.Linear(16,8)
        self.layer5 = nn.Linear(8,4)
        self.layer6 = nn.Linear(4,1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.layer3(x)
        x = self.relu(x)
        x = self.layer4(x)
        x = self.relu(x)
        x = self.layer5(x)
        x = self.relu(x)
        x = self.layer6(x)
        return x

#----------------------------------------------------------
#                 Model and Optimiser
#----------------------------------------------------------

#Pick Model
model = NN_Regression()

optimiser = optim.Adam(model.parameters(), lr=0.01) #load optimiser

#----------------------------------------------------------
#                 Data Preparation
#----------------------------------------------------------

#Load external dataset
dataset = load_dataset("Ammok/apple_stock_price_from_1980-2021")

#Establish the dataset in a pandas dataframe
df = pd.DataFrame(dataset["train"])

#Define the columns
numerical_columns = ["Open","High","Low","Close", "Adj Close","Volume"]

#Put the column info into the pandas dataframe for training
x_data = df[["Open","High","Low","Close","Volume"]].fillna(0)
y_data = df["Adj Close"].fillna(0)

#-------------------------------------------------------
#          Data Scaling and Splitting
#-------------------------------------------------------


scaler_x = StandardScaler() #scale the data
scaler_y = StandardScaler() 
#Create sklearn StandardScaler instances. 
#When fitted they will subtract the mean and divide by the standard deviation (feature-wise), 
#producing zero-mean, unit-variance data.

x_scaled = scaler_x.fit_transform(x_data) #fits the scaler to the data (computes mean & std) and returns the transformed NumPy arra
y_scaled = scaler_y.fit_transform(y_data.values.reshape(-1,1)) #ensures y data is 2D (n_samples, 1) because StandardScaler expects 2D input; result y_scaled will be a 2D column array.

x_train,x_test,y_train,y_test = train_test_split(
x_scaled,y_scaled,train_size=0.8,random_state=2) # split into training and test sets (80% train, 20% test)


x_train = torch.tensor(x_train, dtype=torch.float32) #convert to torch tensors
x_test = torch.tensor(x_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


#-------------------------------------------------------
#                 Training Loop
#-------------------------------------------------------

predictions = model(x_train) #initial prediction (untrained model)

loss = nn.MSELoss() #Mean Squared Error loss function for regression tasks

#-------------------------------------------------------
#                Execute Training
#-------------------------------------------------------


if __name__ == "__main__":

    num_epochs = 1000
    model.train()

    for epoch in range(num_epochs):
        optimiser.zero_grad()
        predictions = model(x_train)
        MSE = loss(predictions,y_train.view(-1,1))
        MSE.backward()
        optimiser.step()

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}] MSE Loss: {MSE.item()}")


    model.eval()

    with torch.no_grad():
        predicted_values = model(x_test)
        eval_MSE = loss(predicted_values,y_test.view(-1,1))

        # ensure CPU numpy arrays and proper shapes
        predicted_unscaled = scaler_y.inverse_transform(predicted_values.numpy())
        actual_unscaled = scaler_y.inverse_transform(y_test.view(-1,1))

    print("\nSample Predictions Vs actual values:")
    n_samples = min(10, len(actual_unscaled))
    #Choose up to 10 samples to print but never more than the number of available rows in actual_unscaled

    for i in range(n_samples):
        pred = predicted_unscaled[i][0]
        actual = actual_unscaled[i][0]
        print(f"Prediction: {pred: .2f}, Actual: {actual: .2f}")

    print(f"\nFinal MSE: {eval_MSE.item():.2f}")

    # numpy method that returns a flattened 1‑D view or copy of the array. 
    # Useful to convert column/2D arrays to 1D for functions that expect 1D inputs (e.g. r2_score).
    # Example: array([[1],[2]]) -> array([1,2]).
    r2 = r2_score(actual_unscaled.ravel(), predicted_unscaled.ravel())

    print(f"\nR² Score: {r2: .4f}")

#-----------------------------------------------------------------------
#                 Save Model and Scalers
#-----------------------------------------------------------------------

    base_dir = Path(__file__).resolve().parent
    print("Saving model and scalers to:", os.getcwd())
    print("Base directory:", base_dir)

    try:
        torch.save({
        "model_state_dict": model.state_dict(),
        "optimiser_state_dict": optimiser.state_dict(),
        "scaler_x": scaler_x,
        "scaler_y": scaler_y
    }, "stocks_model.pt")
        print("Model saved successfully.")
    # Serializes and writes the provided Python object (a dict) to "stocks_model.pt". 
    # Typical usage: later load with ckpt = torch.load("stocks_model.pt") then model.load_state_dict(ckpt["model_state_dict"]),
    # optimiser.load_state_dict(ckpt["optimiser_state_dict"]).
    except Exception as e:
        print(f"Error saving the model: {e}")

    try:
        with open("scaler_x.pkl", "wb") as f:
            pickle.dump(scaler_x, f) #Writes a Python object to an open binary file using pickle serialization.
        with open("scaler_y.pkl", "wb") as f:
            pickle.dump(scaler_y, f)
        print("Scalers saved successfully.")
    except Exception as e:
        print(f"Error saving the scalers: {e}")