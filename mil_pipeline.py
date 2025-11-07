import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import logging
from sklearn.metrics import confusion_matrix, classification_report

# --------- CONFIG ---------
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
FEATURE_DIM = 512  # ResNet18 output
BATCH_SIZE = 1
EPOCHS = 50
LR = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 2
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# --------- DATASET ---------
class VideoBagDataset(Dataset):
    def __init__(self, csv_file, feature_dir):
        self.bags = []
        self.labels = []
        with open(csv_file, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)  # Skip header
            for row in reader:
                if len(row) < 3:
                    continue
                video_id, video_path, anomaly_type = row
                self.bags.append(video_id)
                # Label: 0 if normal, 1 if anomaly
                if anomaly_type.lower().startswith('training_normal') or anomaly_type.lower().startswith('testing_normal') or anomaly_type.lower() == 'normal':
                    self.labels.append(0)
                else:
                    self.labels.append(1)
        self.feature_dir = feature_dir

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, idx):
        video_id = self.bags[idx]
        label = self.labels[idx]
        feature_path = os.path.join(self.feature_dir, video_id + '.npy')
        features = np.load(feature_path)
        features = torch.tensor(features, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.float32)
        return features, label

# --------- MIL MODEL ---------
class AttentionMIL(nn.Module):
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        self.feature_dim = feature_dim
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.tanh = nn.Tanh()
        self.attention = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(feature_dim, 1)

    def forward(self, x):
        H = self.tanh(self.fc1(x))
        A = self.attention(H)
        A = torch.softmax(A, dim=0)
        M = torch.sum(A * x, dim=0)
        out = self.classifier(M)
        return out, A

# --------- TRAINING ---------
def train(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for features, label in tqdm(loader, desc='Training'):
        features = features[0].to(DEVICE)
        label = label.to(DEVICE)
        optimizer.zero_grad()
        output, _ = model(features)
        loss = criterion(output.view(-1), label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = (torch.sigmoid(output) > 0.5).float()
        correct += (pred.view(-1) == label).sum().item()
        total += label.size(0)
    acc = correct / total if total > 0 else 0
    return total_loss / len(loader), acc

def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    total_loss = 0
    correct = 0
    total = 0
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for features, label in tqdm(loader, desc='Evaluating'):
            features = features[0].to(DEVICE)
            label = label.to(DEVICE)
            output, _ = model(features)
            loss = criterion(output.view(-1), label)
            total_loss += loss.item()
            pred = torch.sigmoid(output).item()
            preds.append(pred)
            labels.append(label.item())
            pred_label = 1.0 if pred > 0.5 else 0.0
            if pred_label == label.item():
                correct += 1
            total += 1
    acc = correct / total if total > 0 else 0
    avg_loss = total_loss / len(loader) if len(loader) > 0 else 0
    return preds, labels, avg_loss, acc

# --------- MAIN ---------
def main():
    train_csv = 'Train_Anomaly.csv'
    test_csv = 'Test_Anomaly.csv'
    feature_dir = 'features'
    train_dataset = VideoBagDataset(train_csv, feature_dir)
    test_dataset = VideoBagDataset(test_csv, feature_dir)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    model = AttentionMIL(FEATURE_DIM).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    last_train_loss, last_train_acc = 0, 0
    last_test_loss, last_test_acc = 0, 0
    for epoch in range(EPOCHS):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion)
        _, _, test_loss, test_acc = evaluate(model, test_loader)
        last_train_loss, last_train_acc = train_loss, train_acc
        last_test_loss, last_test_acc = test_loss, test_acc
        logging.info(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

    # Final metrics
    print(f"\nFinal Train Loss: {last_train_loss:.4f} | Final Train Acc: {last_train_acc:.4f}")
    print(f"Final Test Loss: {last_test_loss:.4f} | Final Test Acc: {last_test_acc:.4f}")

    # Confusion matrix on test set
    preds, labels, _, _ = evaluate(model, test_loader)
    y_true = [int(l) for l in labels]
    y_pred = [1 if p > 0.5 else 0 for p in preds]
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly']))

    torch.save(model.state_dict(), 'mil_model.pth')
    logging.info("Model saved as mil_model.pth")

if __name__ == "__main__":
    main()
