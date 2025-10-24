#!/bin/bash

echo "Setting up Are You Sleepy MLOps project..."

# Make scripts executable
chmod +x start_mlflow.sh
chmod +x start_api.sh

# Create app directory
mkdir -p app

echo "Setup complete!"
echo ""
echo "To run the project:"
echo "1. Terminal 1: ./start_mlflow.sh"
echo "2. Terminal 2: python mlflow_model.py  # Register model"
echo "3. Terminal 3: ./start_api.sh"
echo "4. Browser: Open index.html"