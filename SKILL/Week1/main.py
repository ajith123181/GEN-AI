
import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

for i in range(5):
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents="What is Artificial Intelligence? Explain in simple words."
        )

        print("\nSUCCESS!\n")
        print(response.text)
        break

    except Exception as e:
        print("Attempt", i + 1, "failed:", e)

        if i < 4:
            print("Waiting 15 seconds...")
            time.sleep(15)
        else:
            print("Gemini server is still unavailable.")
