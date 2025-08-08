import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.models.evaluation import EvaluationDataset
from mlflow.metrics import MetricValue
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

def create_sample_data():
    """Create sample classification data for demonstration"""
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """Train a simple Random Forest model"""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def expected_facts_evaluator(predictions, targets, metrics=None):
    """
    Custom evaluator that connects to expected facts for evaluation
    
    Args:
        predictions: Model predictions
        targets: Ground truth targets (expected facts)
        metrics: Additional metrics to compute
    
    Returns:
        Dictionary of evaluation results
    """
    results = {}
    
    # Connect predictions to expected facts (targets)
    expected_facts = targets.values if hasattr(targets, 'values') else targets
    model_predictions = predictions.values if hasattr(predictions, 'values') else predictions
    
    # Basic accuracy calculation against expected facts
    accuracy = np.mean(model_predictions == expected_facts)
    results['accuracy_vs_expected_facts'] = MetricValue(accuracy)
    
    # Precision per class against expected facts
    unique_classes = np.unique(expected_facts)
    for cls in unique_classes:
        cls_mask = expected_facts == cls
        if np.sum(cls_mask) > 0:
            cls_accuracy = np.mean(model_predictions[cls_mask] == expected_facts[cls_mask])
            results[f'class_{cls}_accuracy_vs_expected_facts'] = MetricValue(cls_accuracy)
    
    # Calculate disagreement rate with expected facts
    disagreement_rate = np.mean(model_predictions != expected_facts)
    results['disagreement_with_expected_facts'] = MetricValue(disagreement_rate)
    
    # Find most common disagreements
    disagreement_mask = model_predictions != expected_facts
    if np.sum(disagreement_mask) > 0:
        disagreement_pairs = list(zip(
            model_predictions[disagreement_mask],
            expected_facts[disagreement_mask]
        ))
        from collections import Counter
        most_common_disagreements = Counter(disagreement_pairs).most_common(3)
        results['top_disagreement_patterns'] = MetricValue(str(most_common_disagreements))
    
    return results

def main():
    """Main MLflow eval demo"""
    
    # Set MLflow tracking
    mlflow.set_experiment("mlflow_3_eval_demo")
    
    with mlflow.start_run():
        print("Creating sample data...")
        X_train, X_test, y_train, y_test = create_sample_data()
        
        print("Training model...")
        model = train_model(X_train, y_train)
        
        # Log the model
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="random_forest_model",
            signature=signature,
            registered_model_name="demo_rf_model"
        )
        
        # Prepare evaluation dataset with expected facts
        eval_data = pd.DataFrame(X_test)
        eval_data['expected_facts'] = y_test  # These are our expected facts
        
        # Create evaluation dataset
        evaluation_dataset = EvaluationDataset(
            data=eval_data,
            targets='expected_facts',
            name="test_dataset_with_expected_facts"
        )
        
        print("Running MLflow evaluation with expected_facts connection...")
        
        # Run evaluation with connection to expected facts
        results = mlflow.evaluate(
            model=f"runs:/{mlflow.active_run().info.run_id}/random_forest_model",
            data=evaluation_dataset,
            targets="expected_facts",
            model_type="classifier",
            evaluators=["default"],
            custom_metrics=[expected_facts_evaluator],
            evaluator_config={
                "col_mapping": {
                    "inputs": list(eval_data.columns[:-1]),  # All columns except expected_facts
                    "targets": "expected_facts"
                }
            }
        )
        
        print("\nEvaluation Results:")
        print("=" * 50)
        
        # Display key metrics related to expected facts
        metrics = results.metrics
        for metric_name, metric_value in metrics.items():
            if 'expected_facts' in metric_name or 'disagreement' in metric_name:
                print(f"{metric_name}: {metric_value}")
        
        # Log additional information about expected facts alignment
        expected_facts_summary = {
            'total_samples': len(y_test),
            'unique_expected_classes': len(np.unique(y_test)),
            'expected_class_distribution': dict(zip(*np.unique(y_test, return_counts=True)))
        }
        
        mlflow.log_dict(expected_facts_summary, "expected_facts_summary.json")
        
        print(f"\nExpected Facts Summary:")
        print(f"Total samples: {expected_facts_summary['total_samples']}")
        print(f"Unique classes in expected facts: {expected_facts_summary['unique_expected_classes']}")
        print(f"Class distribution: {expected_facts_summary['expected_class_distribution']}")
        
        print(f"\nRun ID: {mlflow.active_run().info.run_id}")
        print("Check MLflow UI for detailed evaluation results!")

if __name__ == "__main__":
    main()