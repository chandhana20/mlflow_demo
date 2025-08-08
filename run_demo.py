#!/usr/bin/env python3
"""
Runner script to demonstrate MLflow 3.0 evaluation with expected_facts
"""

import sys
import os
import subprocess

def run_demo(demo_type="basic"):
    """Run the specified demo type"""
    
    demos = {
        "basic": "mlflow_eval_demo.py",
        "advanced": "expected_facts_connection_example.py"
    }
    
    if demo_type not in demos:
        print(f"Unknown demo type: {demo_type}")
        print(f"Available demos: {list(demos.keys())}")
        return False
    
    script_path = demos[demo_type]
    
    print(f"Running {demo_type} MLflow evaluation demo...")
    print(f"Script: {script_path}")
    print("=" * 60)
    
    try:
        # Run the demo script
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=False, 
                              text=True, 
                              cwd=os.path.dirname(__file__))
        
        if result.returncode == 0:
            print("\n" + "=" * 60)
            print(f"✅ {demo_type.title()} demo completed successfully!")
            print("\nTo view results:")
            print("1. Run 'mlflow ui' in this directory")
            print("2. Open http://localhost:5000 in your browser")
            print("3. Navigate to the experiments to see evaluation results")
        else:
            print(f"❌ Demo failed with return code: {result.returncode}")
            return False
            
    except Exception as e:
        print(f"❌ Error running demo: {str(e)}")
        return False
    
    return True

def main():
    """Main function to run demos"""
    
    print("MLflow 3.0 Evaluation with Expected Facts - Demo Runner")
    print("=" * 60)
    
    # Check if specific demo type is requested
    demo_type = "basic"
    if len(sys.argv) > 1:
        demo_type = sys.argv[1].lower()
    
    # Run the requested demo
    success = run_demo(demo_type)
    
    if success and demo_type == "basic":
        print("\n" + "🔄" * 20)
        print("Want to see the advanced connection examples?")
        print("Run: python run_demo.py advanced")
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())