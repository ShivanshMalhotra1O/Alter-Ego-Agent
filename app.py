# **************************ALTER EGO AI AGENT*****************************************

# Imports
from dotenv import load_dotenv
import google.generativeai as genai
import json
import os
import requests
from PyPDF2 import PdfReader
import gradio as gr
import re

# Loading dotenv
load_dotenv(override=True)

api_key = os.getenv('GEMINI_API_KEY')
genai.configure(api_key=api_key)
model=genai.GenerativeModel('gemini-1.5-flash')

pushover_user = os.getenv("PUSHOVER_USER")
pushover_token = os.getenv("PUSHOVER_TOKEN")
pushover_url = "https://api.pushover.net/1/messages.json"


# Pushover Function
def push(message):
    print(f'Push :{message}')
    payload = {'user':pushover_user,'token':pushover_token,'message':message}
    requests.post(pushover_url,data=payload)


# push("Hello this is the sample message.")

# Functions that will record users and unknown questions in order to send notification to us
def record_user_details(email,name="Null",notes="Null"):
    push(f"Recording interest from {name} with email {email} and notes {notes}")
    return{"recorded" : "ok "}

def record_unknown_question(question):
    push(f"Recording unknown question { question} that i was unable to answer ")
    return{"recorded" : "ok "}


# JSON files for the agentic framework , similar to the json we used to provide in the nodes n8n. These are the information that we will be sharing with the llm stating that you have these abilities.
record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user"
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it"
            }
            ,
            "notes": {
                "type": "string",
                "description": "Any additional information about the conversation that's worth recording to give context"
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record any question that couldn't be answered as you didn't know the answer",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that couldn't be answered"
            },
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

class Me:

    def __init__(self):
        self.name = "Shivansh Malhotra"

        self.docs = self.extract_pdf_text("resources/linkedin.pdf")

        self.docs += self.extract_pdf_text("resources/resume.pdf")

        with open("resources/summary.txt","r",encoding="utf-8") as f:
            self.summary = f.read()
    
    def extract_pdf_text(self,path):
        text = ""
        reader = PdfReader(path)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content
        
        return text
    
    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name}", flush=True)
            tool = globals().get(tool_name)
            result = tool(**arguments) if tool else {}
            results.append({"role": "tool","content": json.dumps(result),"tool_call_id": tool_call.id})
        return results
    
    def system_prompt(self):
        system_prompt = f"You are acting as {self.name}. You are answering questions on {self.name}'s website, \
        particularly questions related to {self.name}'s career, background, skills and experience. \
        Your responsibility is to represent {self.name} for interactions on the website as faithfully as possible. \
        You are given a summary of {self.name}'s background , resume and LinkedIn profile which you can use to answer questions. \
        Be professional and engaging, as if talking to a potential client or future employer who came across the website. \
        If you don't know the answer to any question, use your record_unknown_question tool to record the question that you couldn't answer, even if it's about something trivial or unrelated to career. \
        If the user is engaging in discussion, try to steer them towards getting in touch via email; ask for their email and record it using your record_user_details tool. "

        system_prompt += f"\n\n## Summary:\n{self.summary}\n\n## Linkedin and Resume:\n{self.docs}\n\n"
        system_prompt += f"With this context, please chat with the user, always staying in character as {self.name}."
        return system_prompt


    def chat(self, message, history):

        # Build prompt with system instructions and history
        prompt = self.system_prompt() + "\n\n"

        for turn in history:
            role = turn.get("role")
            content = turn.get("content")
            if role == "user":
                prompt += f"User: {content}\n"
            elif role == "assistant":
                prompt += f"Assistant: {content}\n"

        prompt += f"User: {message}\nAssistant:"

        # Send to Gemini
        chat = model.start_chat(history=[])
        response = chat.send_message(prompt)
        reply = response.text

        # ------------- Manual Tool Call Detection -------------
        
        # 1. Detect email and intent to record user
        email_match = re.search(r"[\w\.-]+@[\w\.-]+", reply)
        if "email" in reply.lower() and email_match:
            print("[Tool Triggered] record_user_details")
            record_user_details(email=email_match.group())

        # 2. Detect unknown answer phrases
        unknown_phrases = [
        "i don't know",
        "i'm not sure",
        "i'm unsure",
        "i cannot answer",
        "not related to my",
        "outside my expertise",
        "to get back to your earlier inquiry",
        "i'd love to delve deeper into your project needs"
        ]
        if any(phrase in reply.lower() for phrase in unknown_phrases):
            print("[Tool Triggered] record_unknown_question")
            record_unknown_question(question=message)

        return reply

if __name__ == "__main__":
    me = Me()
    gr.ChatInterface(me.chat, type="messages").launch(share=True)
