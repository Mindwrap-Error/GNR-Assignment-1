import os
import argparse
import pickle
import cv2
import random
import numpy as np # Only for data processing helpers
from framework.tensor import Tensor
from framework.layers import Module, Conv2d, Linear, ReLU, MaxPool2d, Flatten, Sequential
from framework.loss import CrossEntropyLoss
from framework.optim import SGD
from framework.data import ImageFolder, DataLoader
import math

# Data Augmentation Helpers
def random_crop(img, padding=4):
    # img is (32, 32, 3) float [0, 1]
    # Pad to (40, 40, 3)
    # Using cv2.copyMakeBorder
    h, w, c = img.shape
    padded = cv2.copyMakeBorder(img, padding, padding, padding, padding, cv2.BORDER_REFLECT)
    
    # Random crop back to 32x32
    new_h, new_w, _ = padded.shape
    start_h = random.randint(0, new_h - h)
    start_w = random.randint(0, new_w - w)
    
    return padded[start_h:start_h+h, start_w:start_w+w, :]

def random_horizontal_flip(img, p=0.5):
    if random.random() < p:
        return cv2.flip(img, 1)
    return img

class AugmentedDataset(ImageFolder):
    def __init__(self, root_dir, train=True):
        super().__init__(root_dir)
        self.train = train
        
    def __getitem__(self, index):
        path, label = self.samples[index]
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to load image: {path}")
            
        img = cv2.resize(img, (32, 32))
        img = img.astype(float) / 255.0
        
        if self.train:
            img = random_crop(img)
            img = random_horizontal_flip(img)
            
        # HWC to CHW flat list
        flat_data = []
        for c in range(3):
            for h in range(32):
                for w in range(32):
                    flat_data.append(img[h, w, c])
                    
        return flat_data, label

class BetterCNN(Module):
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Lighter VGG-style (One conv per block to save CPU time)
        # 32x32 input
        
        # Block 1
        self.conv1 = Conv2d(3, 16, 3, padding=1) # 32x32
        self.relu1 = ReLU()
        self.pool1 = MaxPool2d(2, 2) # 16x16
        
        # Block 2
        self.conv2 = Conv2d(16, 32, 3, padding=1) # 16x16
        self.relu2 = ReLU()
        self.pool2 = MaxPool2d(2, 2) # 8x8
        
        # Block 3
        self.conv3 = Conv2d(32, 64, 3, padding=1) # 8x8
        self.relu3 = ReLU()
        self.pool3 = MaxPool2d(2, 2) # 4x4
        
        self.flatten = Flatten()
        
        self.fc1 = Linear(64 * 4 * 4, 256)
        self.relu4 = ReLU()
        self.fc2 = Linear(256, num_classes)
        
        self.layers = Sequential(
            self.conv1, self.relu1, self.pool1,
            self.conv2, self.relu2, self.pool2,
            self.conv3, self.relu3, self.pool3,
            self.flatten,
            self.fc1, self.relu4,
            self.fc2
        )

    def forward(self, x):
        return self.layers(x)
        
    def parameters(self):
        return self.layers.parameters()

def train(args):
    dataset_path = args.dataset
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path {dataset_path} does not exist.")
        return

    print(f"Loading dataset from {dataset_path}...")
    # Use Augmented Dataset
    dataset = AugmentedDataset(dataset_path, train=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    print(f"Classes: {len(dataset.classes)}")
    num_classes = len(dataset.classes)
    
    model = BetterCNN(num_classes=num_classes)
    criterion = CrossEntropyLoss()
    
    # Init optimizer with momentum and weight decay
    optimizer = SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    initial_lr = args.lr
    
    print("Starting training...")
    for epoch in range(args.epochs):
        
        # Step Decay: Reduce LR by factor of 10 every 10 epochs
        current_lr = initial_lr * (0.1 ** (epoch // 10))
        optimizer.lr = current_lr
        print(f"Epoch {epoch+1} LR: {current_lr}")
        
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            loss_val = loss.data.data[0]
            epoch_loss += loss_val
            
            # Accuracy
            logits_flat = list(outputs.data.data)
            B = len(labels)
            C = num_classes
            
            batch_correct = 0
            for b_idx in range(B):
               row = logits_flat[b_idx*C : (b_idx+1)*C]
               pred = row.index(max(row))
               if pred == labels[b_idx]:
                   batch_correct += 1
            
            correct += batch_correct
            total += B
            
            if i % 10 == 0:
                print(f"Epoch {epoch+1}/{args.epochs}, Batch {i}, Loss: {loss_val:.4f}, Acc: {batch_correct/B:.2f}")

        avg_loss = epoch_loss / len(dataloader)
        avg_acc = correct / total
        print(f"Epoch {epoch+1} Completed. Avg Loss: {avg_loss:.4f}, Avg Acc: {avg_acc:.4f}")
        
    save_path = "model_weights.pkl"
    params_data = []
    for p in model.parameters():
        params_data.append(p.data.data) 
        
    with open(save_path, 'wb') as f:
        pickle.dump(params_data, f)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="Path to dataset root folder")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4) # Standard L2
    args = parser.parse_args()
    
    train(args)
