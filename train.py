import os
import argparse
import pickle
from framework.tensor import Tensor
from framework.layers import Module, Conv2d, Linear, ReLU, MaxPool2d, Flatten, Sequential
from framework.loss import CrossEntropyLoss
from framework.optim import SGD
from framework.data import ImageFolder, DataLoader

class MyCNN(Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Architecture:
        # Conv2d (3 -> 6, 5x5)
        # ReLU
        # MaxPool (2x2)
        # Flatten
        # Linear (6 * 14 * 14 -> 120)
        # ReLU
        # Linear (120 -> 84)
        # ReLU
        # Linear (84 -> num_classes)
        
        # Input: 32x32x3
        self.conv1 = Conv2d(3, 6, 5) # Out: 6x28x28 (32-5+1) = 28
        self.relu1 = ReLU()
        self.pool1 = MaxPool2d(2, 2) # Out: 6x14x14
        self.flatten = Flatten()
        self.fc1 = Linear(6*14*14, 120)
        self.relu2 = ReLU()
        self.fc2 = Linear(120, 84)
        self.relu3 = ReLU()
        self.fc3 = Linear(84, num_classes)
        
        self.layers = Sequential(
            self.conv1, self.relu1, self.pool1,
            self.flatten,
            self.fc1, self.relu2,
            self.fc2, self.relu3,
            self.fc3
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
    dataset = ImageFolder(dataset_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    print(f"Classes: {dataset.classes}")
    num_classes = len(dataset.classes)
    
    model = MyCNN(num_classes=num_classes)
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    
    print("Starting training...")
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(dataloader):
            # inputs is Tensor (B, 3, 32, 32)
            # labels is list of ints
            
            # Forward
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # Compute Loss
            loss = criterion(outputs, labels)
            
            # Backward
            loss.backward()
            
            # Optimization
            optimizer.step()
            
            loss_val = loss.data.data[0]
            epoch_loss += loss_val
            
            # Accuracy
            # outputs is (B, C) logit tensor.
            # Need argmax. 
            # Implement argmax in Python for now.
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
        
    # Save model
    # Simple pickle of weights
    save_path = "model_weights.pkl"
    params_data = []
    for p in model.parameters():
        params_data.append(p.data.data) # Save raw vectors
        
    with open(save_path, 'wb') as f:
        pickle.dump(params_data, f)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="Path to dataset root folder")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.0)
    args = parser.parse_args()
    
    train(args)
