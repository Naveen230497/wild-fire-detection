import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ====================== CONFIGURATION ======================
st.set_page_config(
    page_title="🌲 Wildfire Detection AI",
    layout="wide",
    page_icon="🔥"
)

# Initialize device and cache it
@st.cache_resource
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

device = get_device()

# ====================== DATA TRANSFORMS ======================
@st.cache_data
def get_transforms():
    return {
        'train': transforms.Compose([
            transforms.Resize(256),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomResizedCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

# ====================== MODEL DEFINITION ======================
@st.cache_resource
def load_pretrained_model():
    # Use a smaller model for faster loading
    from torchvision.models import resnet18
    model = resnet18(pretrained=True)
    
    # Freeze all layers except the final ones
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    
    # Replace the final layer
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 2)
    )
    
    return model.to(device)

class WildfireDetector:
    def __init__(self):
        self.model = load_pretrained_model()
        self.transforms = get_transforms()['test']
        
        # Try to load trained weights if available
        if os.path.exists("best_model.pth"):
            try:
                state_dict = torch.load("best_model.pth", map_location=device)
                self.model.load_state_dict(state_dict)
            except:
                st.warning("Found saved model but failed to load. Using pretrained weights.")

    def predict(self, image):
        """Make prediction on a single image"""
        img_tensor = self.transforms(image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        return probs

# ====================== STREAMLIT UI ======================
def main():
    st.title("🌲 AI-Powered Wildfire Detection")
    st.markdown("""
    This system detects wildfires in aerial/satellite imagery using deep learning.
    Upload an image to analyze it for fire presence.
    """)
    
    # Initialize the detector (cached)
    if 'detector' not in st.session_state:
        with st.spinner("Loading model (first time may take a moment)..."):
            st.session_state.detector = WildfireDetector()
    
    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        confidence_thresh = st.slider("Confidence Threshold", 0.7, 0.99, 0.85)
        show_details = st.checkbox("Show Detailed Analysis", True)
        st.markdown("---")
        st.subheader("Model Info")
        st.write(f"Device: {'GPU 🔥' if torch.cuda.is_available() else 'CPU'}")
    
    # Image upload and prediction
    st.markdown("---")
    st.subheader("Image Analysis")
    uploaded_file = st.file_uploader("Upload an aerial image", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        try:
            start_time = time.time()
            image = Image.open(uploaded_file).convert("RGB")
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Get prediction
            probs = st.session_state.detector.predict(image)
            prediction = np.argmax(probs)
            confidence = probs[prediction]
            
            # Display results
            with col2:
                st.subheader("Analysis Results")
                
                if confidence < confidence_thresh:
                    st.warning("⚠️ Low confidence prediction")
                
                if prediction == 1:
                    st.error(f"🚨 **WILDFIRE DETECTED** (Confidence: {confidence:.1%})")
                else:
                    st.success(f"✅ **NO WILDFIRE** (Confidence: {confidence:.1%})")
                
                # Probability visualization
                st.subheader("Class Probabilities")
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.barh(['No Fire', 'Fire'], probs, color=['green', 'red'])
                ax.set_xlim(0, 1)
                st.pyplot(fig)
                
                if show_details:
                    st.markdown("---")
                    st.subheader("Technical Details")
                    st.write(f"- **Inference Time:** {time.time()-start_time:.2f}s")
                    st.write(f"- **Model Architecture:** ResNet18 (optimized)")
                    st.write(f"- **Input Resolution:** 224×224px")
        
        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")

if __name__ == "__main__":
    main()