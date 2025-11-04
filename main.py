from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = FastAPI()

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")
model = AutoModelForCausalLM.from_pretrained("EleutherAI/gpt-j-6B")

# Store chat history in memory (simple version)
chat_history = []

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_input = data["prompt"]

    # Add user input to history
    chat_history.append(f"User: {user_input}")

    # Build prompt with system message and recent history
    system_prompt = (
        "You are Nova, a friendly and helpful AI assistant. "
        "You respond clearly, use emojis occasionally, and keep conversations engaging.\n"
    )
    prompt = system_prompt + "\n".join(chat_history[-6:]) + "\nAI:"

    # Generate response
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=150, pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).split("AI:")[-1].strip()

    # Add AI response to history
    chat_history.append(f"AI: {response}")

    return {"response": response}
