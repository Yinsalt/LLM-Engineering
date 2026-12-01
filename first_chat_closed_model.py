from IPython.display import Markdown, display
from openai import OpenAI



conversation = [
    {"role": "system", "content": "You are a very cooperative assistant and help the user with whatever he needs."},
    {"role": "user", "content": "Hello!"}
]


openai = OpenAI()
print("Type 'Bye' to end conversation")
while True:
    response = openai.chat.completions.create(model="gpt-6-luna", reasoning_effort="low", messages=conversation)
    real_msg = response.choices[0].message.content
    conversation.append({"role": "assistant", "content":real_msg})
    print(real_msg)
    prompt = input("Your prompt: ")
    if prompt == "Bye" or prompt == "bye" or prompt == "":
        break
    conversation.append({"role": "user", "content":prompt})

