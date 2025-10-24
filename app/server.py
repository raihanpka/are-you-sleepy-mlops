from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel
from PIL import Image
import base64
import io
import os
import sys
import torch
from torchvision import transforms
import mlflow
import mlflow.pyfunc

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Global model variable
model = None

class EyeDetectionModel:
    """Local Eye Detection Model"""
    
    def __init__(self):
        self.model = None
        self.image_processor = None
        self.transform = None
        
    def load_model(self):
        """Load HuggingFace model"""
        from transformers import AutoImageProcessor, MobileNetV2ForImageClassification
        
        model_path = "MichalMlodawski/open-closed-eye-classification-mobilev2"
        
        print("Loading HuggingFace model...")
        self.image_processor = AutoImageProcessor.from_pretrained(model_path)
        self.model = MobileNetV2ForImageClassification.from_pretrained(model_path)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        
        print("Model loaded successfully!")
        
    def predict(self, image_data):
        """Predict eye state"""
        try:
            # Decode base64 image
            if isinstance(image_data, str):
                if image_data.startswith('data:image'):
                    image_data = image_data.split(',')[1]
                image_bytes = base64.b64decode(image_data)
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            else:
                image = image_data
            
            # Process image
            inputs = self.image_processor(images=image, return_tensors="pt")
            
            # Prediction
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                confidence, predicted = torch.max(probabilities, 1)
            
            prediction_value = predicted.item()
            confidence_pct = confidence.item() * 100
            
            return {
                "prediction": prediction_value,
                "confidence": confidence.item(),
                "confidence_percent": confidence_pct,
                "state": "Open" if prediction_value == 1 else "Closed"
            }
            
        except Exception as e:
            raise Exception(f"Error processing image: {str(e)}")

class ImageRequest(BaseModel):
    image: str

class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    confidence_percent: float
    state: str

def load_model():
    """Load model from MLflow or fallback to direct loading"""
    global model
    try:
        mlflow.set_tracking_uri("http://localhost:5000")
        model_name = "EyeDetectionModel"
        print(f"Loading {model_name} from MLflow...")
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/latest")
        print("✅ Model loaded from MLflow")
        
    except Exception as e:
        print(f"⚠️ MLflow model not found: {e}")
        print("🔄 Loading model directly...")
        
        try:
            model = EyeDetectionModel()
            model.load_model()
            print("✅ Model loaded directly")
        except Exception as e2:
            print(f"❌ Error loading model: {e2}")
            model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("🚀 Starting Eye Detection API...")
    load_model()
    yield
    # Shutdown
    print("🛑 Shutting down Eye Detection API...")

app = FastAPI(
    title="Eye Detection API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict", response_model=PredictionResponse)
async def predict_eye_state(request: ImageRequest):
    """Predict if eyes are open (1) or closed (0)"""
    try:
        if model is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        # Make prediction
        if isinstance(model, EyeDetectionModel):
            result = model.predict(request.image)
        else:
            # MLflow model
            result = model.predict({"image": request.image})
        
        return PredictionResponse(
            prediction=result["prediction"],
            confidence=result["confidence"],
            confidence_percent=result["confidence_percent"],
            state=result["state"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "model_loaded": model is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)