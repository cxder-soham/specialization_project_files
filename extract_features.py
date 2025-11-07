import os
import csv
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.models as models
import cv2
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
# --------- CONFIG ---------
FRAME_SAMPLE_RATE = 8  # Sample every Nth frame
FEATURE_DIM = 512       # ResNet18 last layer output
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 32
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# --------- FEATURE EXTRACTOR ---------
class FeatureExtractor:
    def __init__(self):
        model = models.resnet34(pretrained=True)
        self.model = torch.nn.Sequential(*list(model.children())[:-1])  # Remove FC
        self.model.eval()
        self.model.to(DEVICE)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract(self, frames):
        # frames: list of np.ndarray (H,W,3)
        tensors = [self.transform(f) for f in frames]
        batch = torch.stack(tensors).to(DEVICE)
        with torch.no_grad():
            feats = self.model(batch).squeeze(-1).squeeze(-1)  # (N, 512, 1, 1) -> (N, 512)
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

# --------- MAIN ---------
def main():
    csv_files = ['Train_Anomaly.csv', 'Test_Anomaly.csv']
    features_dir = 'features'
    os.makedirs(features_dir, exist_ok=True)
    extractor = FeatureExtractor()
    processed = set()
    for csv_file in csv_files:
        with open(csv_file, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)  # Skip header
            for row in tqdm(reader, desc=f'Processing {csv_file}'):
                if len(row) < 3:
                    continue
                video_id, video_path, anomaly_type = row
                out_path = os.path.join(features_dir, video_id + '.npy')
                if os.path.exists(out_path):
                    logging.info(f'Skipping {video_id}, features already exist.')
                    continue
                if video_id in processed:
                    continue
                abs_video_path = video_path
                if not os.path.exists(abs_video_path):
                    logging.warning(f'Video not found: {video_path}')
                    continue
                logging.info(f'Extracting features for {video_id} from {abs_video_path}')
                frames = sample_frames(abs_video_path)
                if len(frames) == 0:
                    logging.warning(f'No frames found: {video_path}')
                    continue
                feats = []
                for i in tqdm(range(0, len(frames), BATCH_SIZE), desc=f'Extracting batches for {video_id}', leave=False):
                    batch_frames = frames[i:i+BATCH_SIZE]
                    batch_feats = extractor.extract(batch_frames)
                    feats.append(batch_feats)
                feats = np.concatenate(feats, axis=0)
                np.save(out_path, feats)
                logging.info(f'Saved features: {out_path}')
                processed.add(video_id)
    logging.info(f'Feature extraction complete. Features saved in {features_dir}')

if __name__ == '__main__':
    main()
