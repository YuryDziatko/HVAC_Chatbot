from transformers import pipeline
from fastapi import FastAPI

app = FastAPI()

chat_pipeline = pipeline(
    "text-generation",
    model="google/gemma-2-2b-it",
    device_map=None,      # <— no auto offloading
    dtype="float32" # CPU-safe type
)

# chat_pipeline = pipeline(
#     "text-generation",
#     model="google/gemma-2-2b-it",
#     device_map="cpu",
#     low_cpu_mem_usage=True
# )


@app.post("/chat")
def chat_endpoint(message: str):
    result = chat_pipeline(
        message,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    return {"response": result[0]["generated_text"]}


# uvicorn f_api:app --reload