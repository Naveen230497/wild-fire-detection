import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path

# ====================== CONFIGURATION ======================
st.set_page_config(
    page_title="🌲 Wildfire Detection AI",
    layout="wide",
    page_icon="🔥"
)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ====================== PERFORMANCE OPTIMIZATIONS ======================
@st.cache_resource
def load_pretrained_model():
    """Load pretrained model with optimized settings"""
    # Use a smaller model architecture
    model = models.resnet18(pretrained=True)  # Changed from resnet50 to resnet18
    
    # Freeze all layers initially
    for param in model.parameters():
        param.requires_grad = False
        
    # Unfreeze only the last layer
    for param in model.layer4.parameters():
        param.requires_grad = True
        
    # Simplified classifier head
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),  # Reduced further
        nn.ReLU(),
        nn.Dropout(0.1),  # Reduced dropout
        nn.Linear(128, 2)
    )
    return model.to(device)

# ====================== DATA PIPELINE ======================
class WildfireDataset(Dataset):
    def __init__(self, root_dir, transform=None, max_samples=500):  # Reduced max samples
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['nofire', 'fire']
        self.image_paths = []
        self.labels = []
        
        # Load images from both classes
        for label, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            try:
                # Get first N images only
                image_files = sorted(os.listdir(class_dir))[:max_samples]
                image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                
                for img_name in image_files:
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(label)
            except Exception as e:
                continue

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            # Use faster image loading with PIL's lazy loading
            with Image.open(self.image_paths[idx]) as img:
                # Resize during loading to save memory
                img = img.resize((224, 224))
                image = img.convert('RGB')
                if self.transform:
                    image = self.transform(image)
                return image, self.labels[idx]
        except Exception as e:
            return torch.zeros(3, 224, 224), 0

# Simplified data transformations
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@st.cache_resource
def load_datasets():
    try:
        # Load smaller subsets
        train_data = WildfireDataset(TRAIN_PATH, train_transform, max_samples=300)
        test_data = WildfireDataset(TEST_PATH, test_transform, max_samples=100)
        
        if len(train_data) == 0 or len(test_data) == 0:
            return None, None
            
        return train_data, test_data
    except Exception as e:
        return None, None

# ====================== TRAINING FUNCTION ======================
def train_model(model, train_loader, test_loader, epochs=3):  # Reduced epochs
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    best_acc = 0.0
    progress_bar = st.progress(0)
    status_text = st.empty()
    metrics_placeholder = st.empty()
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        start_time = time.time()
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Update progress less frequently
            if i % 10 == 0:
                progress = (i + 1 + epoch * len(train_loader)) / (epochs * len(train_loader))
                progress_bar.progress(min(progress, 1.0))
                status_text.text(f"Epoch {epoch+1}/{epochs} | Batch {i+1}/{len(train_loader)}")
        
        # Simplified validation
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
        
        # Display metrics
        with metrics_placeholder.container():
            st.subheader(f"Epoch {epoch+1} Results")
            col1, col2 = st.columns(2)
            col1.metric("Train Loss", f"{running_loss/len(train_loader):.4f}")
            col2.metric("Accuracy", f"{val_acc:.2f}%")
    
    return model

# ====================== STREAMLIT UI ======================
def main():
    st.title("🌲 Optimized Wildfire Detection")
    st.markdown("""
    This system detects wildfires in aerial/satellite imagery using deep learning.
    **Optimized for faster performance** with reduced training time.
    """)
    
    # Setup dataset paths
    global TRAIN_PATH, TEST_PATH
    TRAIN_PATH = os.path.join("dataset-forest_fire", "Training and Validation")
    TEST_PATH = os.path.join("dataset-forest_fire", "Testing")
    
    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        confidence_thresh = st.slider("Confidence Threshold", 0.7, 0.99, 0.85)
        
        st.markdown("---")
        st.subheader("Performance Info")
        st.write(f"Device: {'GPU 🔥' if torch.cuda.is_available() else 'CPU'}")
        st.write("Model: ResNet18 (Lightweight)")
        st.write("Training: 3 epochs (Fast Mode)")
    
    # Load data and model
    with st.spinner("Loading model and data..."):
        train_data, test_data = load_datasets()
        if train_data is None or test_data is None:
            st.error("""
            ❌ Dataset not found. Please ensure the folder structure exists.
            """)
            return
    
    # Use smaller batch size
    train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=16, shuffle=False)
    
    model = load_pretrained_model()
    if os.path.exists("best_model.pth"):
        model.load_state_dict(torch.load("best_model.pth", map_location=device))
        st.success("✅ Loaded trained model (Fast Mode)")
    else:
        with st.spinner("Training model in fast mode (3 epochs)..."):
            model = train_model(model, train_loader, test_loader, epochs=3)
    
    # Image upload and prediction
    st.markdown("---")
    st.subheader("Image Analysis")
    uploaded_file = st.file_uploader("Upload an aerial image", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        try:
            start_time = time.time()
            image = Image.open(uploaded_file).convert("RGB")
            
            # Resize before displaying to speed up
            display_image = image.resize((400, 400))
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(display_image, caption="Uploaded Image", use_column_width=True)
            
            # Preprocess and predict
            with torch.no_grad():
                # Resize before transform
                image = image.resize((224, 224))
                image_tensor = test_transform(image).unsqueeze(0).to(device)
                outputs = model(image_tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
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
                
                # Simple probability display
                st.write(f"**No Fire Probability:** {probs[0]:.1%}")
                st.write(f"**Fire Probability:** {probs[1]:.1%}")
                
                st.write(f"**Processing Time:** {time.time()-start_time:.2f} seconds")
        
        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")

if __name__ == "__main__":
    main()