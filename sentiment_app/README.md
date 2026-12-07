# Movie review sentiment

The Flask app serves English movie review sentiment scores. It loads the serialized Keras model and vocabulary once per server process. The artifact bundle includes the model, SavedModel, exact preprocessing configuration and fixtures used to verify prediction parity.

## Run locally

Use Python 3.12. Install `requirements.txt` from the deployment archive and start the production WSGI server from the extracted directory.

```bash
python -m pip install -r requirements-runtime-lock.txt
waitress-serve --listen=127.0.0.1:8080 --call sentiment_app.app:create_app
```

Open `http://127.0.0.1:8080`. `GET /` serves the interface. `POST /predict` accepts a JSON object with a `text` field and returns a positive-class score and a sentiment or uncertainty status. The app declines empty, very short and predominantly unknown inputs.

## Host the app

Use a Python-capable host with the application and artifact bundle together. Start the same WSGI factory with the port and network binding supplied by the host. The server requires no GPU. In the source repository, the app defaults to `sentiment_artifacts/deployment`. `SENTIMENT_ARTIFACT_DIR` can point to an alternate deployment bundle.

The model was evaluated on English IMDb movie reviews. Its score is an uncalibrated measure of positive sentiment. Neutral, mixed and out-of-domain language can receive either polarity or an uncertain result.
