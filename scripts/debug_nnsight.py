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

with lma.generate(max_new_tokens=2) as gen:
    shapes = []
    vals = []
    
    for i, prompt in enumerate(prompts):
        with gen.invoke(prompt):
            embed = lma.model.embed_tokens
            if i == 0:
                # Only trace the shapes for the first sequence to avoid clutter
                for _ in range(5):
                    shapes.append(embed.input[0].shape.save())
                    vals.append(embed.input[0].save())
                    embed.next()

print("Invocations for prompt 0:")
for s, v in zip(shapes, vals):
    try:
        print("Shape:", s.value)
        print("Val:", v.value)
    except:
        pass
