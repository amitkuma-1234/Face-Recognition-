import torch
import torch.nn as nn


# ==========================================
# Face Recognition CNN Model
# ==========================================
class FaceCNN(nn.Module):

    # Constructor
    def __init__(self, num_classes):
        super(FaceCNN, self).__init__()

        # ==================================
        # Feature Extraction Layers
        # ==================================
        # CNN image se important features learn karega.

        self.features = nn.Sequential(

            # ---------- Block 1 ----------

            # RGB Image (3 Channels) -> 32 Feature Maps
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Image Size:
            # 128x128 -> 64x64
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ---------- Block 2 ----------

            # 32 Feature Maps -> 64 Feature Maps
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # 64x64 -> 32x32
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ---------- Block 3 ----------

            # 64 Feature Maps -> 128 Feature Maps
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # 32x32 -> 16x16
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # ==================================
        # Embedding Layer
        # ==================================
        # Ye face ki unique feature vector banata hai.

        self.embedding = nn.Sequential(

            nn.Flatten(),

            # 128 x 16 x 16 = 32768
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),

            # Final Embedding Size = 128
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # ==================================
        # Classification Layer
        # ==================================
        # Training ke time person ki class predict karega.

        self.classifier = nn.Linear(128, num_classes)

    # ==================================
    # Forward Function
    # ==================================
    def forward(self, x):

        # Step 1 : Feature Extraction
        x = self.features(x)

        # Step 2 : Generate Face Embedding
        embedding = self.embedding(x)

        # Step 3 : Predict Person
        output = self.classifier(embedding)

        return output

    # ==================================
    # Get Face Embedding
    # ==================================
    # create_embeddings.py aur predict.py
    # is function ko use karenge.
    def get_embedding(self, x):

        x = self.features(x)

        embedding = self.embedding(x)

        return embedding