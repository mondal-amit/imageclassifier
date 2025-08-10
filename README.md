# Cat & Dog Classifier

This repository contains a Cat vs Dog image classifier and a Streamlit app to demo it.

## Contents
- `improved_app.py` - Streamlit app for inference (loads `cat_dog_classifier.h5`).
- `cat_dog_classifier.h5` - (not included) pretrained Keras model file. Place your model here.
- `Dockerfile` - Example containerization file.
- `requirements.txt` - Python dependencies.
- `tests/` - unit tests (preprocessing test included).
- `developer_guide.pdf` - Detailed developer documentation (generated).

## Quickstart (local)
1. Create & activate a virtualenv:
   ```bash
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place your trained model file `cat_dog_classifier.h5` in the repository root.
4. Run the Streamlit app:
   ```bash
   streamlit run improved_app.py
   ```

## Run with Docker
```bash
docker build -t cat-dog-classifier:latest .
docker run -p 8501:8501 cat-dog-classifier:latest
```

## Tests
```bash
pytest -q
```

## Notes & Next Steps
- Consider using GPU-enabled images if you need faster inference.
- For production APIs, separate model serving (TF Serving or FastAPI) from the frontend.
