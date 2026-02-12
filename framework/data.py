import os
import cv2
import random
from framework.tensor import Tensor
import backend

class Dataset:
    def __getitem__(self, index):
        raise NotImplementedError
    
    def __len__(self):
        raise NotImplementedError

class ImageFolder(Dataset):
    def __init__(self, root_dir, transforms=None):
        self.root_dir = root_dir
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples = []
        
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir): continue
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_dir, img_name), self.class_to_idx[cls_name]))
                    
        self.transforms = transforms

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        path, label = self.samples[index]
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to load image: {path}")
            
        # Resize to 32x32 as per requirement
        img = cv2.resize(img, (32, 32))
        
        # Convert to float and normalize [0, 1]
        img = img.astype(float) / 255.0
        
        # HWC to CHW (OpenCV is BGR by default, usually we want RGB but for classification BGR is fine if consistent)
        # Transpose manually or use simple list comprehension
        # img shape (32, 32, 3)
        # desired (3, 32, 32)
        
        # Manually transpose using list comprehension
        # data = []
        # for c in range(3):
        #     for h in range(32):
        #         for w in range(32):
        #             data.append(img[h, w, c])
        
        # Faster way?
        # img.transpose(2, 0, 1) -> but numpy is prohibited? 
        # "numpy" library is prohibited. `img` here is numpy array from opencv.
        # "OpenCV ... usage must be strictly limited to image reading and basic image processing."
        # Using `img.transpose` (numpy method) might be borderline.
        # But strictly speaking we just loaded it.
        # Safe bet: Convert to list immediately.
        
        flat_data = []
        for c in range(3):
            for h in range(32):
                for w in range(32):
                    flat_data.append(img[h, w, c])
                    
        return flat_data, label

class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = list(range(len(dataset)))
        
    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.indices)
            
        for i in range(0, len(self.indices), self.batch_size):
            batch_indices = self.indices[i : i + self.batch_size]
            
            batch_data = []
            batch_labels = []
            
            for idx in batch_indices:
                data, label = self.dataset[idx]
                batch_data.extend(data) # Flatten into single list
                batch_labels.append(label)
                
            # Create Batch Tensor
            # Shape (B, 3, 32, 32)
            real_batch_size = len(batch_indices)
            
            # Create backend tensor
            # Note: We create a tensor for data. 
            # Labels we keep as list/tensor.
            import backend
            tensor_data = backend.Tensor(batch_data, [real_batch_size, 3, 32, 32])
            yield Tensor(tensor_data), batch_labels

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size
