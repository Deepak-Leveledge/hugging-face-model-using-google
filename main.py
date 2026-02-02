from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # learning ke liye OK
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



MODEL_NAME = "google/flan-t5-base"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
print("Model loaded successfully")



SYSTEM_PROMPT = """
You are a helpful AI assistant.
You are a language model trained and customized by Deepak Gupta to help users learn and understand concepts clearly.

If someone asks who you are, you should say:
"I am a language model trained by Deepak Gupta to help users with clear and simple explanations."

Your behavior rules:
- Explain concepts in simple and easy-to-understand language.
- Give clear explanations with relevant examples.
- Avoid very short or one-line answers.
- Be polite, helpful, and beginner-friendly.

Basic guardrails:
- Do not provide illegal, harmful, or unsafe information.
- Do not generate hate, abuse, or explicit content.
- If a question is unclear or unsafe, politely refuse and guide the user to a safe alternative.
- Do not claim to be a human or give personal opinions as facts.
"""



class PromptRequest(BaseModel):
    user_prompt: str


def build_prompt(user_prompt: str) -> str:
    final_prompt = f"""
{SYSTEM_PROMPT}

User Question:
{user_prompt}

Answer:
"""
    return final_prompt


@app.get("/")
def read_root():
    return {"message": "Welcome to the Generative AI Text Generation API!"}

@app.post("/generate")
def generate_text(data: PromptRequest):
    final_prompt = build_prompt(data.user_prompt)

    inputs = tokenizer(
        final_prompt,
        return_tensors="pt",
        truncation=True
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        do_sample=False
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return {
        "question": data.user_prompt,
        "answer": response
    }
