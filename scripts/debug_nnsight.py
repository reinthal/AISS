import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer
from nnsight import LanguageModel

tokenizer = AutoTokenizer.from_pretrained("nvidia/Llama-3.3-Nemotron-Super-49B-v1", trust_remote_code=True)
tokenizer.padding_side = "left"
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    "/workspace/models/nemotron-49b",
    device_map="auto",
    torch_dtype=t.bfloat16,
    load_in_4bit=True,
    trust_remote_code=True
)

lma = LanguageModel(model, tokenizer=tokenizer)

prompts = ["def foo():\n", "def bar():\n"]
tok_batch = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

print("Input shape:", tok_batch["input_ids"].shape)

with lma.generate(input_ids=tok_batch["input_ids"], attention_mask=tok_batch["attention_mask"], max_new_tokens=2) as gen:
    shapes = []
    # Don't use .next(), just capture all invocations
    embed = lma.model.embed_tokens
    # nnsight records all invocations in the proxy
    for i in range(5): # trace first 5 invocations
        shapes.append(embed.input[0].save())
        embed.next()

print("Invocations:")
for s in shapes:
    try:
        print(s.value)
    except:
        pass
