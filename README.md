# ML Pipeline - Cancer Detection API

An end-to-end MLOps pipeline for breast cancer detection.

## Tech Stack
- **ML**: scikit-learn (Random Forest, 96.49% accuracy)
- **Experiment Tracking**: MLflow
- **API**: FastAPI + Swagger UI
- **CI/CD**: GitHub Actions

## How to Run
```bash
pip install -r requirements.txt
python ml/train.py
python -m uvicorn app.main:app --reload
```

## API Endpoints
- `GET /` - Health check
- `GET /health` - Status
- `POST /predict` - Cancer prediction

## CI/CD
Every push to main automatically trains the model and tests the API.