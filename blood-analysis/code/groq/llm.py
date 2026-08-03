from groq import Groq
from dotenv import dotenv_values

# 1. Get your API key safely (your code!)
env_values = dotenv_values("./app.env")
my_key = env_values['api_key']

# 2. Start Groq with your key
client = Groq(api_key=my_key)

# 3. The number from your object detection program
white_blood_cells = 45 

# 4. Write instructions for the LLM 
instructions = f"A patient test shows {white_blood_cells} white blood cells in the picture. You are a medical assistant. Tell the doctor what a high, low, or normal number means for this patient in a short, clear paragraph."

# 5. Ask Groq
chat_completion = client.chat.completions.create(
    messages=[
        {
            "role": "user",
            "content": instructions,
        }
    ],
    model="llama3-8b-8192", 
)

# 6. Print the answer!
answer = chat_completion.choices[0].message.content
print("Report Note for Doctor:")
print(answer)