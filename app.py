from fastapi import FastAPI, Query
import pickle

app = FastAPI()

# =========================
# LOAD MODELS
# =========================
with open("model.pkl", "rb") as f:
    models = pickle.load(f)

print("✅ Models Loaded")

# =========================
# HOME ROUTE
# =========================
@app.get("/")
def home():

    return {
        "message": "Forecast API Running Successfully"
    }

# =========================
# FORECAST ROUTE
# =========================
@app.get("/forecast")
def forecast(
    state: str = Query(...)
):

    # CHECK STATE
    if state not in models:

        return {
            "error": "State not found"
        }

    model, model_name = models[state]

    # 8 WEEKS
    steps = 56

    # PROPHET FORECAST
    future = model.make_future_dataframe(
        periods=steps
    )

    forecast = model.predict(future)

    preds = forecast['yhat'][-steps:]

    # ROUND VALUES
    preds = [round(x, 2) for x in preds]

    return {
        "state": state,
        "model_used": model_name,
        "forecast": preds
    }