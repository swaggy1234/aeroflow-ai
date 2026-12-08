"""Build step for hosting: train the task-duration model once and save it (MODEL_CACHE).

    MODEL_CACHE=aeroflow_model.pkl python -m aeroflow.live.prebuild
"""
import os
import pickle
import time

from aeroflow.live.livesim import train_estimator

if __name__ == "__main__":
    path = os.environ.get("MODEL_CACHE", "aeroflow_model.pkl")
    t = time.time()
    est = train_estimator()
    with open(path, "wb") as f:
        pickle.dump(est, f)
    print(f"Trained the task-duration model in {time.time() - t:.0f} s -> {path}")
