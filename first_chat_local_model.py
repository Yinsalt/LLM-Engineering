from IPython.display import Markdown, display
from openai import OpenAI


gemma_url = "http://localhost:11434/v1"
api_key="ollama"


conversation = [
    {"role": "system", "content": "You are a very cooperative assistant and help the user with whatever he needs."},
    {"role": "user", "content": "Hello!"}
]


gemma = OpenAI(base_url=gemma_url,api_key=api_key)
print("Type 'Bye' to end conversation")
while True:
    response = gemma.chat.completions.create(model="gemma4", reasoning_effort="low", messages=conversation)
    real_msg = response.choices[0].message.content
    conversation.append({"role": "assistant", "content":real_msg})
    print(real_msg)
    prompt = input("Your prompt: ")
    if prompt == "Bye" or prompt == "bye" or prompt == "":
        break
    conversation.append({"role": "user", "content":prompt})

    
