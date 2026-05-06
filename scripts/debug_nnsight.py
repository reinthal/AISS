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

print("Actual input_ids shape:", tok_batch["input_ids"].shape)

# Let's bypass lma.generate() interceptor and trace model.generate directly
with lma.trace() as tracer:
    out = model.generate(
        input_ids=tok_batch["input_ids"],
        attention_mask=tok_batch["attention_mask"],
        max_new_tokens=2
    )
    
    shapes = []
    vals = []
    embed = lma.model.embed_tokens
    for i in range(5):
        shapes.append(embed.input[0].shape.save())
        vals.append(embed.input[0].save())
        embed.next()

print("Invocations:")
for s, v in zip(shapes, vals):
    try:
        print("Shape:", s.value)
        print("Val:", v.value)
    except:
        pass
