from llama_cpp import Llama

model_path = "models/MamayLM-Gemma-2-9B-IT-v0.1.Q8_0.gguf"

#Завантаження моделі
llm = Llama(
    model_path=model_path,
    n_ctx=4096,
    n_threads=15,
    n_gpu_layers= 20,
)

history = ""

print("=== Український консольний чат на MamayLM ===")
print("Для виходу введіть: \\q\n")

while True:
    user_input = input("Користувач: ").strip()

    if user_input.lower() == "\\q":
        print("Завершення роботи...")
        break

    history += f"Користувач: {user_input}\nБот: "

    output = llm(
        history,
        max_tokens=300,
        temperature=0.7,
        top_p=0.9,
        # stop=["</s>"],
    )
    reply = output["choices"][0]["text"].strip()

    print(f"Бот: {reply}\n")
    history += reply + "\n"