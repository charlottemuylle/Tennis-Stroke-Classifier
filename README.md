# Tennis Stroke Classifier

Recognising tennis strokes (forehand, backhand and serve) from smartphone motion sensors with machine learning.

The data was recorded with the [phyphox](https://phyphox.org) app (accelerometer + gyroscope, ~100 Hz) on a phone strapped to the forearm, while playing real strokes with a racket and a ball. Four players took part, giving 146 strokes in total. A model recognises the stroke type and is available through a FastAPI endpoint, which can be run locally or in Docker.

## How it works

1. `src/load.py` reads a phyphox recording and combines both sensors into one table.
2. `src/segment.py` finds every stroke as a peak in the total acceleration and cuts out one second around it. Peaks have to be at least 3 seconds apart, because a serve has two peaks (the swing back and the hit).
3. Two models are compared: a logistic regression (`src/train_baseline.py`) and a small 1D-CNN in PyTorch (`src/train_cnn.py`).
4. Both are evaluated with leave-one-person-out: train on three players and test on the fourth, so the model is always tested on someone it has never seen.
5. `src/train_final.py` trains the final model on all players, and `api/main.py` uses it to recognise the strokes in an uploaded recording.

## Results

Both models recognise almost all strokes correctly, even for a player they have never seen. The logistic regression does slightly better than the 1D-CNN. With this little data the simple model is enough, so the API uses the logistic regression. The confusion matrices below show which strokes get mixed up.

<p>
  <img src="results/confusion_baseline.png" width="45%">
  <img src="results/confusion_cnn.png" width="45%">
</p>

It helps to train on several players. Everyone plays a stroke a little differently, so a model trained on a single player can miss strokes of someone with another style.

## Running it

With Docker (the model is trained during the build):

```bash
docker build -t tennis-api .
docker run -p 8000:8000 tennis-api
```

Then open `http://localhost:8000/docs`, choose **POST /predict**, upload a recording from `data/raw/` and click **Execute**.

Without Docker:

```bash
pip install -r requirements.txt
python -m src.segment
python -m src.train_baseline   # or src.train_cnn
python -m src.train_final
uvicorn api.main:app --reload
```

## Limitations and next steps

The dataset is small (four players) and everything was recorded with one phone in the same position on the forearm, so the results are an indication rather than proof. The strokes were played one by one with short pauses in between; the segmentation relies on those pauses. Possible next steps: a smaller wearable sensor, more and more varied players, recognising strokes during a continuous rally, and predicting the next stroke in a rally.