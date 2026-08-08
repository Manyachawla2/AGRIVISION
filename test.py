import pickle

model = pickle.load(open("model.pkl", "rb"))
print("Model loaded successfully")

scaler = pickle.load(open("scaler.pkl", "rb"))
print("Scaler loaded successfully")