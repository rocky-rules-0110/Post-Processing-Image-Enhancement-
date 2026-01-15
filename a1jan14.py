import os
import requests
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO

# Prefer environment variable for the API key, fall back to config.py if present
try:
    from config import HF_API_KEY as CONFIG_HF_API_KEY
except Exception:
    CONFIG_HF_API_KEY = None

HF_API_KEY = os.getenv("HF_API_KEY") or CONFIG_HF_API_KEY
if not HF_API_KEY:
    raise RuntimeError("HF_API_KEY not set. Set the HF_API_KEY environment variable or add it to config.py")


def generate_image_from_text(prompt):
    """Generate an image from text using the Hugging Face Inference API.

    This requests image bytes (PNG) by setting the Accept header. If the
    model returns JSON (errors or other payloads), we parse and raise a
    clear error instead of passing invalid bytes to PIL.
    """
    API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-3-medium-diffusers"
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Accept": "image/png",
    }
    payload = {"inputs": prompt}

    response = requests.post(API_URL, headers=headers, json=payload)

    content_type = response.headers.get("content-type", "")
    # If the response is JSON, it's likely an error message or other info
    if content_type.startswith("application/json"):
        try:
            data = response.json()
        except Exception:
            raise Exception(f"Unexpected JSON response (status {response.status_code}) and could not decode JSON: {response.text}")
        # If there's an 'error' field, surface it
        if isinstance(data, dict) and data.get("error"):
            raise Exception(f"API error: {data.get('error')}")
        raise Exception(f"Unexpected JSON response from API (status {response.status_code}): {data}")

    if response.status_code != 200:
        raise Exception(f"Request failed with status code {response.status_code}: {response.text}")

    # Try to open the image bytes with PIL
    try:
        image = Image.open(BytesIO(response.content))
        # Ensure the image is loaded (deferred IO) so subsequent operations won't fail
        image.load()
        return image
    except Exception as e:
        raise Exception(f"Failed to decode image from response: {e}")

def post_process_image(image):
    enhancer = ImageEnhance.Brightness(image)
    bright_image = enhancer.enhance(1.2)
    enhancer = ImageEnhance.Contrast(bright_image)
    contrast_image = enhancer.enhance(1.3)
    soft_focus_image = contrast_image.filter(ImageFilter.GaussianBlur(radius=2))
    return soft_focus_image

def main():
    print("Welcome to the Post-Processing Magic Workshop!")
    print("This program generates an image from text and applies post-processing effects")
    print("Type 'exit' to quit.\n")

    while True:
        user_input=input("Enter a description for the image (or 'exit' to quit):\n")
        if user_input.lower() == 'exit':
            print("Exiting the program. Goodbye!")
            break
        try:
            print("\nGenerating Image...")
            image=generate_image_from_text(user_input)
            print("Applying Post-Processing Effects...\n")
            processed_image=post_process_image(image)
            processed_image.show()
            save_option=input("Do you want to save the processed image? (yes/no): ").strip().lower()
            if save_option=="yes":
                file_name=input("Enter a name for the image file (without extension): ").strip()
                processed_image.save(f"{file_name}.png")
                print(f"Image saved as {file_name}.png\n")
            print("-"*80+"\n")
        except Exception as e:
            print(f"An error occurred: {e}\n")

if __name__=="__main__":
    main()
