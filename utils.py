# utils.py
# ----------------------------
# Central place for default values and sensible ranges to keep UI tight.
# Ranges based on describe() stats from the California Housing dataset. :contentReference[oaicite:3]{index=3}
# ----------------------------

def load_metadata():
    # Defaults roughly around medians; ranges padded from dataset stats.
    # (Ref: df.describe() in your tutorial for typical ranges.) :contentReference[oaicite:4]{index=4}
    defaults = {
        "MedInc": 3.53,        # ~ median
        "HouseAge": 29.0,
        "AveRooms": 5.23,
        "AveBedrms": 1.05,
        "Population": 1166.0,
        "AveOccup": 2.82,
        "Latitude": 34.26,
        "Longitude": -118.49,
    }
    ranges = {
        "MedInc": (0.5, 12.0),
        "HouseAge": (1.0, 100.0),
        "AveRooms": (0.5, 15.0),
        "AveBedrms": (0.3, 6.0),
        "Population": (1.0, 10000.0),
        "AveOccup": (0.5, 20.0),
        "Latitude": (32.0, 42.0),
        "Longitude": (-125.0, -114.0),
    }
    return {"defaults": defaults, "ranges": ranges}
