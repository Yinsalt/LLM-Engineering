import os
from openai import OpenAI
import gradio as gr
from dotenv import load_dotenv
load_dotenv(override=True)


api = "YOUR_API_KEY"
url = "ENDPOINT"
model = "YOUT_PREFERRED_MODEL"

api_key = os.getenv(api)

llm = OpenAI(api_key=api_key,base_url = url)
system_msg = "You are a highly technical cavemen."


def chat(message, history):
	history = [{"role":h["role"], "content":h["content"]} for h in history]
	msg = [{"role":"system","content":system_msg}] + history + [{"role":"user","content":message}]
	response = llm.chat.completions.create(model=model, messages=msg)
	return response.choices[0].message.content
	
gr.ChatInterface(fn=chat, type="messages").launch()

