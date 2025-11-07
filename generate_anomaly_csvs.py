import os
import csv
import random

# Set this to your anomaly data root directory
ANOMALY_ROOT = '/home/student/Desktop/Dataset/UCF_Crimes/UCF_Crimes/Videos'  # <-- Change this to your actual path

TRAIN_CSV = '/home/student/Desktop/Train_Anomaly.csv'
TEST_CSV = '/home/student/Desktop/Test_Anomaly.csv'
SPLIT_RATIO = 0.8  # 80% train, 20% test

def collect_anomaly_videos(root_dir):
    video_entries = []
    for anomaly_type in os.listdir(root_dir):
        anomaly_path = os.path.join(root_dir, anomaly_type)
        if not os.path.isdir(anomaly_path):
            continue
        for fname in os.listdir(anomaly_path):
            if fname.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                video_id = os.path.splitext(fname)[0]
                full_path = os.path.abspath(os.path.join(anomaly_path, fname))
                video_entries.append({
                    'Video_ID': video_id,
                    'Path': full_path,
                    'Anomaly_Type': anomaly_type
                })
    return video_entries

def write_csv(filepath, entries):
    with open(filepath, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['Video_ID', 'Path', 'Anomaly_Type'])
        writer.writeheader()
        for entry in entries:
            writer.writerow(entry)

def main():
    videos = collect_anomaly_videos(ANOMALY_ROOT)
    random.shuffle(videos)
    split_idx = int(len(videos) * SPLIT_RATIO)
    train_videos = videos[:split_idx]
    test_videos = videos[split_idx:]
    write_csv(TRAIN_CSV, train_videos)
    write_csv(TEST_CSV, test_videos)
    print(f"Train CSV written to {TRAIN_CSV} ({len(train_videos)} entries)")
    print(f"Test CSV written to {TEST_CSV} ({len(test_videos)} entries)")

if __name__ == '__main__':
    main()
