import os
import argparse
import pickle
from framework.tensor import Tensor
from framework.layers import Module, Conv2d, Linear, ReLU, MaxPool2d, Flatten, Sequential
from framework.loss import CrossEntropyLoss
from framework.data import ImageFolder, DataLoader
from train import MyCNN # Reuse model definition

def evaluate(args):
    dataset_path = args.dataset
    model_path = args.model
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path {dataset_path} does not exist.")
        return
        
    print(f"Loading dataset from {dataset_path}...")
    dataset = ImageFolder(dataset_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Classes: {dataset.classes}")
    num_classes = len(dataset.classes)
    
    # Load Model
    model = MyCNN(num_classes=num_classes)
    
    # Load weights
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found.")
        return
        
    print(f"Loading weights from {model_path}...")
    with open(model_path, 'rb') as f:
        params_data = pickle.load(f)
        
    # Assign weights to parameters
    # Assuming order is preserved (it is if architecture is same)
    params = list(model.parameters())
    if len(params) != len(params_data):
        print("Error: Model architecture mismatch (parameter count)")
        return
        
    import backend
    for p, data_vec in zip(params, params_data):
        # Update backend tensor data
        # We need to create a new backend tensor with proper shape
        # p.data is the backend tensor.
        # We can re-assign p.data
        p.data = backend.Tensor(data_vec, p.shape)
        
    print("Starting evaluation...")
    correct = 0
    total = 0
    
    for i, (inputs, labels) in enumerate(dataloader):
        outputs = model(inputs)
        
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
            print(f"Batch {i}, Acc: {batch_correct/B:.2f}")

    avg_acc = correct / total
    print(f"Evaluation Completed. Accuracy: {avg_acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="Path to evaluation dataset")
    parser.add_argument("model", help="Path to model weights pickle")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    
    evaluate(args)
