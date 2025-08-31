import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image

class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()
        self.layer1 = nn.Conv2d(3, 64, 9, padding=4)
        self.layer2 = nn.Conv2d(64, 32, 5, padding=2)
        self.layer3 = nn.Conv2d(32, 3, 5, padding=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x

model = SRCNN().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for X, Y, _ in train_loader:
        X, Y = X.to(device), Y.to(device)
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, Y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    valid_loss = 0
    with torch.no_grad():
        for X, Y, _ in valid_loader:
            X, Y = X.to(device), Y.to(device)
            outputs = model(X)
            loss = criterion(outputs, Y)
            valid_loss += loss.item()
    valid_loss /= len(valid_loader)

    print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}")

model.eval()
with torch.no_grad():
    X, Y, names = next(iter(test_loader))
    X, Y = X.to(device), Y.to(device)
    preds = model(X)

    for i in range(min(5, len(X))):
        save_image(X[i], os.path.join(OUTPUT_DIR, f"{names[i]}_LR.png"))
        save_image(Y[i], os.path.join(OUTPUT_DIR, f"{names[i]}_HR.png"))
        save_image(preds[i], os.path.join(OUTPUT_DIR, f"{names[i]}_SR.png"))

print(f"샘플 결과 이미지 {OUTPUT_DIR}에 저장됨")
