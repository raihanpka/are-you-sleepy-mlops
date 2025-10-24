import mlflow
import mlflow.pyfunc
import torch
from transformers import AutoImageProcessor, MobileNetV2ForImageClassification
from PIL import Image
import io
import base64
from torchvision import transforms

class EyeDetectionMLflowModel(mlflow.pyfunc.PythonModel):
    """MLflow model for eye detection - returns 0 (closed) or 1 (open)"""
    
    def load_context(self, context):
        """Load model and processor"""
        model_path = "MichalMlodawski/open-closed-eye-classification-mobilev2"
        
        print("Loading HuggingFace model...")
        # Load model components (sama seperti kode asli)
        self.image_processor = AutoImageProcessor.from_pretrained(model_path)
        self.model = MobileNetV2ForImageClassification.from_pretrained(model_path)
        self.model.eval()
        
        # Image transformations (sama seperti kode asli)
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        
        print("Model loaded successfully!")
    
    def predict(self, context, model_input):
        """Predict eye state - returns 0 (closed) or 1 (open)"""
        try:
            # Handle input
            if isinstance(model_input, dict):
                image_data = model_input.get('image', model_input)
            else:
                image_data = model_input
            
            # Decode base64 image
            if isinstance(image_data, str):
                if image_data.startswith('data:image'):
                    image_data = image_data.split(',')[1]
                image_bytes = base64.b64decode(image_data)
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            else:
                image = image_data
            
            # Process image using image_processor (SAMA PERSIS)
            inputs = self.image_processor(images=image, return_tensors="pt")
            
            # Prediction using the model (SAMA PERSIS)
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                confidence, predicted = torch.max(probabilities, 1)
            
            # Format hasil SAMA seperti kode asli
            prediction_value = predicted.item()  # 0 or 1
            confidence_pct = confidence.item() * 100  # Percentage like original
            
            return {
                "prediction": prediction_value,  # 0 or 1
                "confidence": confidence.item(),  # Raw confidence
                "confidence_percent": confidence_pct,  # Percentage
                "state": "Open" if prediction_value == 1 else "Closed"
            }
            
        except Exception as e:
            raise Exception(f"Error processing image: {str(e)}")

def register_model():
    """Register model with MLflow"""
    mlflow.set_tracking_uri("http://localhost:5050")
    
    experiment_name = "eye-detection-experiment"
    try:
        mlflow.create_experiment(experiment_name)
    except:
        pass
    
    mlflow.set_experiment(experiment_name)
    
    print("🔄 Registering eye detection model...")
    
    with mlflow.start_run(run_name="eye_detection_binary_classifier"):
        # Log parameters sesuai kode asli
        mlflow.log_param("model_type", "MobileNetV2")
        mlflow.log_param("model_source", "MichalMlodawski/open-closed-eye-classification-mobilev2")
        mlflow.log_param("output_format", "binary (0=Closed, 1=Open)")
        mlflow.log_param("input_format", "base64 image")
        mlflow.log_param("image_size", "256x256")
        mlflow.log_param("framework", "transformers + pytorch")
        
        # Register model
        model = EyeDetectionMLflowModel()
        
        mlflow.pyfunc.log_model(
            artifact_path="eye_detection_model",
            python_model=model,
            registered_model_name="EyeDetectionModel",
            pip_requirements=[
                "torch>=2.0.0",
                "torchvision>=0.15.0", 
                "transformers>=4.35.0",
                "pillow>=10.0.0"
            ]
        )
        
        print("✅ Model registered successfully!")
        return mlflow.active_run().info.run_id

if __name__ == "__main__":
    try:
        run_id = register_model()
        print(f"🎉 Model registered with run ID: {run_id}")
    except Exception as e:
        print(f"Error: {e}")