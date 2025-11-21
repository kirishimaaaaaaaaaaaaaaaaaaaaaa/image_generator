import os
import requests
from io import BytesIO
from PIL import Image, ImageEnhance, ImageFilter
from config import HF_API_KEY

# HuggingFace Router Endpoint (new 2025 style)
def generate_image_from_text(prompt: str, model_name="CompVis/stable-diffusion-v1-4") -> Image.Image:
    url = f"https://router.huggingface.co/hf-inference/models/{model_name}"
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {"inputs": prompt}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        if response.status_code != 200:
            raise Exception(f"Request failed: {response.status_code} → {response.text}")
        
        # Convert response bytes to PIL Image
        image = Image.open(BytesIO(response.content))
        return image

    except requests.exceptions.RequestException as e:
        raise Exception(f"Request failed: {e}")

# Optional post-processing for better visuals
def post_process_image(image: Image.Image) -> Image.Image:
    bright = ImageEnhance.Brightness(image).enhance(1.2)
    contrast = ImageEnhance.Contrast(bright).enhance(1.3)
    soft = contrast.filter(ImageFilter.GaussianBlur(radius=2))
    return soft

def main():
    print("Welcome to the Text-to-Image Generator!")
    print("Type 'exit' to quit.\n")

    while True:
        prompt = input("Enter a description for the image:\n").strip()
        if prompt.lower() == "exit":
            print("Goodbye!")
            break

        try:
            print("Generating image...")
            image = generate_image_from_text(prompt)

            print("Applying post-processing...")
            processed = post_process_image(image)
            processed.show()

            save_option = input("Do you want to save this image? (yes/no): ").strip().lower()
            if save_option == "yes":
                file_name = input("Enter file name (without extension): ").strip() or "generated_image"
                # Keep only safe filename characters
                file_name = "".join(c for c in file_name if c.isalnum() or c in ("_", "-")).rstrip()
                processed.save(f"{file_name}.png")
                print(f"Image saved as {file_name}.png\n")

        except Exception as e:
            print(f"An error occurred: {e}\n")

        print("-" * 80 + "\n")

if __name__ == "__main__":
    main()
