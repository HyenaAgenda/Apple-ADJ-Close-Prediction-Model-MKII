import pickle
import torch
import time
from Train_Model import NN_Regression

#local scaler
with open("scaler_x.pkl", "rb") as f:
    scaler_x = pickle.load(f)

with open("scaler_y.pkl", "rb") as f:
    scaler_y = pickle.load(f)

model = NN_Regression()
model.load_state_dict(torch.load("stocks_model.pt"))
model.eval()




print(f"Welcome to the Model")
print(f"Please Enter the Following\nOpen,High,Low,Close,Volume")
time.sleep(1)
Open = input ("Open: ")
High = input ("High: ")
Low = input ("Low: ")
Close = input ("Close: ")
Volume_in = input ("Volume: ")
Volume = float(Volume_in.replace(",",""))
print("Processing . . .")
time.sleep(1)

new_data = [[Open,High,Low,Close,Volume]]

new_data_scaled = scaler_x.transform(new_data)

new_data_tensor = torch.tensor(new_data_scaled, dtype = torch.float32)


model.eval()
with torch.no_grad():
    prediction = model(new_data_tensor)
    prediction_unscaled = scaler_y.inverse_transform(prediction.numpy())

print("Proccesed . . .")
time.sleep(1)
print(f"\n Prediction : {prediction_unscaled}")
print("This is the predicted Adjusted closing price after company actions and divdends etc")
