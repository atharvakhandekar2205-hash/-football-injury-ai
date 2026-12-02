# Football Injury AI Backend

FastAPI + SQLite + Scikit-learn.

## Start

source venv/bin/activate
uvicorn main:app --reload --port 8000

## Documentation

http://localhost:8000/docs

## Important

The initial injury screening endpoint is a transparent workload heuristic,
not a clinically validated injury probability.

ML training requires a labelled CSV dataset.
