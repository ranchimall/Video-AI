import os
import torch
from PIL import Image
from diffusers import AutoencoderKL
from torchvision import transforms

DEVICE = "cuda"

vae = AutoencoderKL.from_pretrained(
    "stabilityai/sdxl-vae",
    torch_dtype=torch.float32
).to(DEVICE)

transform = transforms.Compose([
    transforms.ToTensor(),
])

def encode_image(path):
    img = Image.open(path).convert("RGB")

    w, h = img.size

    # VAE requires dimensions divisible by 8
    w = (w // 8) * 8
    h = (h // 8) * 8

    img = img.resize((w, h), Image.LANCZOS)

    x = transform(img)
    x = x.unsqueeze(0).to(
        DEVICE,
        dtype=torch.float32
    )

    x = x * 2 - 1

    with torch.no_grad():
        latent = vae.encode(x).latent_dist.mean

    latent = latent * vae.config.scaling_factor

    return latent, (w, h)

def decode_latent(latent):

    latent = latent / vae.config.scaling_factor

    with torch.no_grad():
        img = vae.decode(latent).sample

    img = (img / 2 + 0.5).clamp(0,1)

    img = img[0].permute(1,2,0)
    img = (img.cpu().numpy()*255).astype("uint8")

    return Image.fromarray(img)

# ---------- MORPH ----------    

os.makedirs("frames", exist_ok=True)

latentA, sizeA = encode_image("Modinew.png")
latentB, sizeB = encode_image("Musknew.png")
latentC, sizeC = encode_image("People.png")

# IMPORTANT:
# Both images should end up same dimensions.
# If not, resize one image beforehand.

print("latentA:", latentA.shape)
print("latentB:", latentB.shape)

num_frames = 60

for i in range(num_frames):

    t = i / (num_frames - 1)

    latent = (1 - t) * latentA + t * latentB

    frame = decode_latent(latent)

    frame.save(
        f"frames1/frame_{i:04d}.png"
    )

for i in range(num_frames):

    t = i / (num_frames - 1)

    latent = (1 - t) * latentB + t * latentC

    frame = decode_latent(latent)

    frame.save(
        f"frames2/frame_{i:04d}.png"
    )    

print("Done!")
