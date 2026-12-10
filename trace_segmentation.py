import os
import numpy as np
import torch
import torchvision
import scipy.signal
import echonet
import matplotlib.pyplot as plt

# --------------------------------------------------
# Selected real TEST video
# --------------------------------------------------
filename = "0X100CF05D141FF143.avi"
video_path = os.path.expanduser(
    "~/datasets/EchoNet-Dynamic/Videos/" + filename
)

weights_path = "deeplabv3_resnet50_random.pt"

# Exact normalization values from our EchoNet training set
mean = np.array([32.374207, 32.527596, 32.82678], dtype=np.float32)
std = np.array([49.558495, 49.65591, 49.97534], dtype=np.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
print("Video:", filename)

# --------------------------------------------------
# Load original video
# EchoNet returns shape: channels x frames x height x width
# --------------------------------------------------
video = echonet.utils.loadvideo(video_path).astype(np.float32)

print("Original video shape:", video.shape)

# Normalize exactly as EchoNet dataset does
video_normalized = (
    video - mean.reshape(3, 1, 1, 1)
) / std.reshape(3, 1, 1, 1)

# Segmentation model processes individual frames:
# frames x channels x height x width
x = torch.from_numpy(
    video_normalized.transpose(1, 0, 2, 3)
)

print("Segmentation input shape:", tuple(x.shape))

# --------------------------------------------------
# Build DeepLabV3-ResNet50
# --------------------------------------------------
model = torchvision.models.segmentation.deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    aux_loss=False
)

model.classifier[-1] = torch.nn.Conv2d(
    model.classifier[-1].in_channels,
    1,
    kernel_size=model.classifier[-1].kernel_size
)

model = torch.nn.DataParallel(model)
model.to(device)

# Load official EchoNet segmentation checkpoint
checkpoint = torch.load(weights_path, map_location=device)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

print("Loaded segmentation checkpoint from epoch:", checkpoint["epoch"])

# --------------------------------------------------
# Segment every frame
# --------------------------------------------------
predictions = []

with torch.no_grad():
    for i in range(0, x.shape[0], 20):
        batch = x[i:i + 20].to(device)
        output = model(batch)["out"]
        predictions.append(output.cpu().numpy())

logit = np.concatenate(predictions, axis=0)[:, 0, :, :]

# Binary LV mask
mask = logit > 0

# LV area = number of predicted LV pixels in each frame
size = mask.sum(axis=(1, 2))

print("Number of segmented frames:", len(size))
print("Minimum LV area:", int(size.min()))
print("Maximum LV area:", int(size.max()))

# --------------------------------------------------
# Same systole detection used by EchoNet
# --------------------------------------------------
trim_min = sorted(size)[round(len(size) ** 0.05)]
trim_max = sorted(size)[round(len(size) ** 0.95)]
trim_range = trim_max - trim_min

systole = scipy.signal.find_peaks(
    -size,
    distance=20,
    prominence=(0.50 * trim_range)
)[0]

print("Detected systolic frames:", systole.tolist())

# --------------------------------------------------
# Save REAL per-frame segmentation results
# --------------------------------------------------
output_csv = "trace_segmentation_results.csv"

with open(output_csv, "w") as f:
    f.write("Frame,LV_Pixels,Detected_Systole\n")

    for frame, area in enumerate(size):
        f.write(
            f"{frame},{int(area)},"
            f"{1 if frame in systole else 0}\n"
        )

print("Saved:", output_csv)

# --------------------------------------------------
# Save visual of one real systolic frame
# --------------------------------------------------
frame_id = 24

original = video[:, frame_id, :, :].transpose(1, 2, 0)
original = np.clip(original, 0, 255).astype(np.uint8)

predicted_mask = mask[frame_id]

# Create overlay
overlay = original.copy()
overlay[predicted_mask, 0] = 255

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(original)
axes[0].set_title("Original Frame 24")
axes[0].axis("off")

axes[1].imshow(predicted_mask, cmap="gray")
axes[1].set_title("Predicted LV Mask")
axes[1].axis("off")

axes[2].imshow(overlay)
axes[2].set_title("LV Segmentation Overlay")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("frame24_segmentation.png", dpi=200)
plt.close()

print("Saved: frame24_segmentation.png")
