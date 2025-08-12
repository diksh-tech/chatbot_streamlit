from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
print(api_key)

models = client.models.list()
for m in models.data:
    print(m.id)