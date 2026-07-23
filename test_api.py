import requests

url = "http://127.0.0.1:8000/predict"

with open("test_images/healthy.JPG", "rb") as image:
    response = requests.post(
        url,
        files={"file": image}
    )

print(response.json())