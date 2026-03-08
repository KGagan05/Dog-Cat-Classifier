import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# -----------------------------
# 1. Image Transformations
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((150,150)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])

# -----------------------------
# 2. Load Dataset
# -----------------------------

train_dataset = ImageFolder(
    root="data/train",
    transform=transform
)

test_dataset = ImageFolder(
    root="data/test",
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32
)

print("Classes:", train_dataset.classes)

# -----------------------------
# 3. CNN Model
# -----------------------------

class CatDogCNN(nn.Module):

    def __init__(self):
        super(CatDogCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)

        self.pool = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(64 * 36 * 36, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):

        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)

        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x


model = CatDogCNN()

# -----------------------------
# 4. Loss and Optimizer
# -----------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# 5. Training
# -----------------------------

epochs = 10

for epoch in range(epochs):

    running_loss = 0

    for images, labels in train_loader:

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss:.4f}")

# -----------------------------
# 6. Testing Accuracy
# -----------------------------

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("Test Accuracy:", accuracy)

# -----------------------------
# 7. Save Model
# -----------------------------

torch.save(model.state_dict(), "cat_dog_model.pth")

print("Model saved successfully!")