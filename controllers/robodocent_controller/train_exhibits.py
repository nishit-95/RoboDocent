import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# 1. Image preprocessing (MobileNetV2 expects 224x224 normalized RGB)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

dataset = datasets.ImageFolder("dataset", transform=transform)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
class_names = dataset.classes
print("Classes found:", class_names)

# 2. Load pre-trained MobileNetV2 and freeze base layers
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
for param in model.features.parameters():
    param.requires_grad = False

# Replace the final classification layer for your 5 classes
model.classifier[1] = nn.Linear(model.last_channel, len(class_names))

# 3. Train for 10 epochs (takes ~1-2 minutes on CPU)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)

model.train()
for epoch in range(10):
    running_loss = 0.0
    for images, labels in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch + 1}/10 - Loss: {running_loss / len(loader):.4f}")

# 4. Save weights AND class names together
torch.save({
    "model_state_dict": model.state_dict(),
    "class_names": class_names
}, "exhibit_model.pth")

print("Saved exhibit_model.pth successfully!")