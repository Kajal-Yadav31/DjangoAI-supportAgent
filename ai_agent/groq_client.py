from decouple import config
from groq import Groq


client=Groq(
        api_key=config("GROQ_API_KEY")
    )

response = client.chat.completions.create(
    model=config("GROQ_MODEL"),
    messages=[
        {
            "role": "user",
            "content": "Do you know Pandas?"
        }
    ],
    max_tokens=1024
)

print(response.choices[0].message.content)