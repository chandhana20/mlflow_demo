# MLflow 3.0 Evaluation Demo with Expected Facts

This demo shows how to use MLflow 3.0's evaluation capabilities with connection to expected_facts for model validation.

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the basic demo:
```bash
python run_demo.py basic
```

3. Run the advanced connection examples:
```bash
python run_demo.py advanced
```

4. View results in MLflow UI:
```bash
mlflow ui
```

## Demo Files

- `mlflow_eval_demo.py` - Basic MLflow 3.0 evaluation with expected_facts
- `expected_facts_connection_example.py` - Advanced connection methods
- `run_demo.py` - Demo runner script
- `requirements.txt` - Dependencies

## Key Features Demonstrated

- **Expected Facts Connection**: How to connect model predictions to ground truth expected facts
- **Custom Evaluators**: Creating evaluators that validate against expected facts
- **Multiple Connection Methods**: Direct, database, file, and API-based fact retrieval
- **Comprehensive Metrics**: Accuracy, error rates, and class-wise performance against expected facts
- **MLflow 3.0 Integration**: Full integration with MLflow's evaluation framework

## Expected Facts Connection Methods

1. **Direct**: Connect directly to facts in the evaluation dataset
2. **Database**: Retrieve expected facts from database queries
3. **File**: Load expected facts from external files
4. **API**: Fetch expected facts via REST API calls

Each method includes proper error handling and validation against the expected facts.