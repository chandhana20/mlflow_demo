"""
Advanced example showing different ways to connect to expected_facts in MLflow 3.0 evaluation
"""

import mlflow
import pandas as pd
import numpy as np
from mlflow.models.evaluation import EvaluationDataset
from mlflow.metrics import MetricValue
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

class ExpectedFactsConnector:
    """
    A comprehensive connector class for handling expected_facts in MLflow evaluations
    """
    
    def __init__(self, facts_source="ground_truth"):
        self.facts_source = facts_source
        self.connection_methods = {
            "direct": self._connect_direct,
            "database": self._connect_database,
            "file": self._connect_file,
            "api": self._connect_api
        }
    
    def _connect_direct(self, data, target_column="expected_facts"):
        """Direct connection to expected facts in the dataset"""
        return data[target_column].values
    
    def _connect_database(self, connection_string, query):
        """Connect to expected facts from database (simulated)"""
        # In real implementation, you would use actual database connection
        print(f"Simulating database connection to: {connection_string}")
        print(f"Executing query: {query}")
        # Return simulated facts
        return np.random.randint(0, 2, 100)
    
    def _connect_file(self, file_path, column_name="truth"):
        """Connect to expected facts from external file"""
        print(f"Loading expected facts from: {file_path}")
        # In real implementation, load from actual file
        return np.random.randint(0, 2, 100)
    
    def _connect_api(self, api_endpoint, headers=None):
        """Connect to expected facts via API"""
        print(f"Fetching expected facts from API: {api_endpoint}")
        # In real implementation, make actual API call
        return np.random.randint(0, 2, 100)
    
    def get_expected_facts(self, method="direct", **kwargs):
        """Get expected facts using specified connection method"""
        if method not in self.connection_methods:
            raise ValueError(f"Unknown method: {method}")
        return self.connection_methods[method](**kwargs)

def create_expected_facts_evaluator(facts_connector, connection_config):
    """
    Factory function to create evaluator with expected_facts connection
    """
    def evaluator(predictions, targets, metrics=None):
        """Evaluator that connects to expected facts"""
        results = {}
        
        # Get expected facts using the connector
        expected_facts = facts_connector.get_expected_facts(**connection_config)
        
        # Ensure we have the right number of facts
        if len(expected_facts) != len(predictions):
            expected_facts = expected_facts[:len(predictions)]
        
        # Convert to numpy arrays for comparison
        preds = predictions.values if hasattr(predictions, 'values') else np.array(predictions)
        facts = np.array(expected_facts)
        
        # Core evaluation metrics against expected facts
        accuracy = np.mean(preds == facts)
        results['expected_facts_accuracy'] = MetricValue(accuracy)
        
        # Confidence in expected facts alignment
        alignment_confidence = accuracy * 100
        results['expected_facts_confidence'] = MetricValue(alignment_confidence)
        
        # Detailed analysis
        correct_predictions = np.sum(preds == facts)
        total_predictions = len(preds)
        error_rate = (total_predictions - correct_predictions) / total_predictions
        
        results['expected_facts_error_rate'] = MetricValue(error_rate)
        results['correct_vs_expected_facts'] = MetricValue(correct_predictions)
        results['total_comparisons'] = MetricValue(total_predictions)
        
        # Class-wise analysis against expected facts
        unique_classes = np.unique(facts)
        for cls in unique_classes:
            cls_mask = facts == cls
            if np.sum(cls_mask) > 0:
                cls_accuracy = np.mean(preds[cls_mask] == facts[cls_mask])
                results[f'expected_facts_class_{cls}_accuracy'] = MetricValue(cls_accuracy)
        
        return results
    
    return evaluator

def demonstrate_expected_facts_connections():
    """Demonstrate various ways to connect to expected_facts"""
    
    print("MLflow 3.0 Expected Facts Connection Demo")
    print("=" * 50)
    
    # Create sample data
    X, y = make_classification(n_samples=200, n_features=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
    
    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    mlflow.set_experiment("expected_facts_connection_demo")
    
    with mlflow.start_run():
        # Log the model
        mlflow.sklearn.log_model(model, "model")
        
        # Method 1: Direct connection to expected facts
        print("\n1. Direct Connection to Expected Facts")
        print("-" * 40)
        
        facts_connector = ExpectedFactsConnector()
        eval_data = pd.DataFrame(X_test)
        eval_data['expected_facts'] = y_test
        
        evaluation_dataset = EvaluationDataset(
            data=eval_data,
            targets='expected_facts',
            name="direct_expected_facts"
        )
        
        direct_evaluator = create_expected_facts_evaluator(
            facts_connector,
            {"method": "direct", "data": eval_data, "target_column": "expected_facts"}
        )
        
        results_direct = mlflow.evaluate(
            model=f"runs:/{mlflow.active_run().info.run_id}/model",
            data=evaluation_dataset,
            targets="expected_facts",
            model_type="classifier",
            custom_metrics=[direct_evaluator]
        )
        
        # Method 2: Simulated database connection
        print("\n2. Database Connection to Expected Facts")
        print("-" * 40)
        
        db_evaluator = create_expected_facts_evaluator(
            facts_connector,
            {
                "method": "database",
                "connection_string": "postgresql://user:pass@localhost/facts_db",
                "query": "SELECT truth_value FROM expected_facts WHERE experiment_id = 'demo'"
            }
        )
        
        # Method 3: File-based expected facts
        print("\n3. File-based Expected Facts Connection")
        print("-" * 40)
        
        file_evaluator = create_expected_facts_evaluator(
            facts_connector,
            {
                "method": "file",
                "file_path": "/path/to/expected_facts.csv",
                "column_name": "ground_truth"
            }
        )
        
        # Method 4: API-based expected facts
        print("\n4. API-based Expected Facts Connection")
        print("-" * 40)
        
        api_evaluator = create_expected_facts_evaluator(
            facts_connector,
            {
                "method": "api",
                "api_endpoint": "https://api.company.com/expected-facts/v1/get",
                "headers": {"Authorization": "Bearer token123"}
            }
        )
        
        # Display results
        print("\nEvaluation Results with Expected Facts:")
        print("=" * 50)
        
        for metric_name, metric_value in results_direct.metrics.items():
            if 'expected_facts' in metric_name:
                print(f"{metric_name}: {metric_value}")
        
        # Log connection metadata
        connection_metadata = {
            "supported_methods": ["direct", "database", "file", "api"],
            "current_method": "direct",
            "facts_source": "ground_truth_labels",
            "connection_status": "successful",
            "total_facts_compared": len(y_test)
        }
        
        mlflow.log_dict(connection_metadata, "expected_facts_connection_info.json")
        
        print(f"\nConnection metadata logged to MLflow")
        print(f"Run ID: {mlflow.active_run().info.run_id}")

if __name__ == "__main__":
    demonstrate_expected_facts_connections()