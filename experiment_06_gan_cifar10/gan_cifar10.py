# Experiment 6: Implement a Generative Adversarial Network (GAN) using
# PyTorch to generate CIFAR-10 images
# Code from DL Lab Manual

import torch
import torch.nn as nn
from torch.optim import Adam
from torchvision import datasets, transforms, utils
import matplotlib.pyplot as plt
import numpy as np

# 1 Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
LATENT_DIM = 100
EPOCHS = 10

# 2 Dataset (CIFAR-10)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)  # scale to [-1, 1]
])

loader = torch.utils.data.DataLoader(
    datasets.CIFAR10("./data", train=True, download=True, transform=transform),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# 2.5 Show Original Dataset
real_batch, _ = next(iter(loader))
grid = utils.make_grid(real_batch[:16], nrow=4, normalize=True)
plt.title("Original CIFAR-10 Images (Input)")
plt.imshow(np.transpose(grid, (1, 2, 0)))
plt.axis("off")
plt.show()

# 3 Generator
G = nn.Sequential(
    nn.ConvTranspose2d(LATENT_DIM, 256, 4, 1, 0),
    nn.BatchNorm2d(256),
    nn.ReLU(True),
    nn.ConvTranspose2d(256, 128, 4, 2, 1),
    nn.BatchNorm2d(128),
    nn.ReLU(True),
    nn.ConvTranspose2d(128, 64, 4, 2, 1),
    nn.BatchNorm2d(64),
    nn.ReLU(True),
    nn.ConvTranspose2d(64, 3, 4, 2, 1),
    nn.Tanh()
).to(device)

# 4 Discriminator
D = nn.Sequential(
    nn.Conv2d(3, 64, 4, 2, 1),
    nn.LeakyReLU(0.2, True),
    nn.Conv2d(64, 128, 4, 2, 1),
    nn.BatchNorm2d(128),
    nn.LeakyReLU(0.2, True),
    nn.Conv2d(128, 256, 4, 2, 1),
    nn.BatchNorm2d(256),
    nn.LeakyReLU(0.2, True),
    nn.Conv2d(256, 1, 4, 1, 0)
).to(device)

# 5 Loss & Optimizers
criterion = nn.BCEWithLogitsLoss()
opt_G = Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

# 6 Training Loop
for epoch in range(EPOCHS):
    for i, (real, _) in enumerate(loader):
        real = real.to(device)
        batch_size = real.size(0)
        real_labels = torch.ones(batch_size, 1, device=device)
        fake_labels = torch.zeros(batch_size, 1, device=device)

        # Train Discriminator
        z = torch.randn(batch_size, LATENT_DIM, 1, 1, device=device)
        fake = G(z)

        opt_D.zero_grad()
        loss_real = criterion(D(real).view(-1, 1), real_labels)
        loss_fake = criterion(D(fake.detach()).view(-1, 1), fake_labels)
        loss_D = (loss_real + loss_fake) / 2
        loss_D.backward()
        opt_D.step()

        # Train Generator
        opt_G.zero_grad()
        loss_G = criterion(D(fake).view(-1, 1), real_labels)
        loss_G.backward()
        opt_G.step()

        if (i + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}] "
                  f"Batch {i + 1}/{len(loader)} "
                  f"D Loss: {loss_D.item():.4f} "
                  f"G Loss: {loss_G.item():.4f}")

    # 7 Show Output (4x4 Grid)
    with torch.no_grad():
        z = torch.randn(16, LATENT_DIM, 1, 1, device=device)
        generated = G(z).cpu()
        grid = utils.make_grid(generated, nrow=4, normalize=True)
        plt.title("Training Output")
        plt.imshow(np.transpose(grid, (1, 2, 0)))
        plt.axis("off")
        plt.show()