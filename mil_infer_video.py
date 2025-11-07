import os
import sys
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.models as models
import cv2
from tqdm import tqdm
import logging

# --------- CONFIG ---------
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
FRAME_SAMPLE_RATE = 16
FEATURE_DIM = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 32
MODEL_PATH = '/home/student/Desktop/mil_model (RESNET18).pth'
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# --------- MIL MODEL ---------
class AttentionMIL(torch.nn.Module):
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        self.feature_dim = feature_dim
        self.fc1 = torch.nn.Linear(feature_dim, hidden_dim)
        self.tanh = torch.nn.Tanh()
        self.attention = torch.nn.Linear(hidden_dim, 1)
        self.classifier = torch.nn.Linear(feature_dim, 1)

    def forward(self, x):
        H = self.tanh(self.fc1(x))
        A = self.attention(H)
        A = torch.softmax(A, dim=0)
        M = torch.sum(A * x, dim=0)
        out = self.classifier(M)
        return out, A

# --------- FEATURE EXTRACTOR ---------
class FeatureExtractor:
    def __init__(self):
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model = torch.nn.Sequential(*list(model.children())[:-1])
        self.model.eval()
        self.model.to(DEVICE)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract(self, frames):
        tensors = [self.transform(f) for f in frames]
        batch = torch.stack(tensors).to(DEVICE)
        with torch.no_grad():
            feats = self.model(batch).squeeze(-1).squeeze(-1)
        return feats.cpu().numpy()

# --------- VIDEO TO FRAMES ---------
def sample_frames(video_path, sample_rate=FRAME_SAMPLE_RATE):
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pbar = tqdm(total=total, desc=f'Reading frames', leave=False)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_rate == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    return frames

# --------- INFERENCE ---------
def infer(video_path):
    logging.info(f'Processing video: {video_path}')
    frames = sample_frames(video_path)
    if len(frames) == 0:
        logging.error('No frames found in video.')
        return
    extractor = FeatureExtractor()
    feats = []
    for i in tqdm(range(0, len(frames), BATCH_SIZE), desc='Extracting features'):
        batch_frames = frames[i:i+BATCH_SIZE]
        batch_feats = extractor.extract(batch_frames)
        feats.append(batch_feats)
    feats = np.concatenate(feats, axis=0)
    feats_tensor = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
    model = AttentionMIL(FEATURE_DIM)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        output, attention = model(feats_tensor)
        anomaly_score = torch.sigmoid(output).item()
        attention = attention.cpu().numpy().flatten()
    print(f'\nAnomaly Score: {anomaly_score:.4f}')
    if anomaly_score > 0.5:
        print('Anomaly detected in video!')
    else:
        print('No anomaly detected in video.')
    # Show where: print top-5 frames/clips with highest attention
    topk = min(5, len(attention))
    top_indices = attention.argsort()[-topk:][::-1]
    print(f'\nTop {topk} anomalous frame indices (sampled): {top_indices}')
    print(f'Attention scores for these frames: {attention[top_indices]}')
    print('Frame indices are with respect to sampled frames (every', FRAME_SAMPLE_RATE, 'frames).')
    fps = 30  # assumed FPS
    print('\nTimestamps for top anomalous frames:')
    for idx in top_indices:
        frame_num = int(idx) * FRAME_SAMPLE_RATE
        seconds = frame_num / fps
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        timestamp = f"{h:02d}:{m:02d}:{s:06.3f}"
        print(f"Frame {frame_num} (index {idx}): {timestamp} (sec: {seconds:.2f})")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python mil_infer_video.py <video_path>')
        sys.exit(1)
    video_path = sys.argv[1]
    infer(video_path)
