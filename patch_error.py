import sys

def patch_file():
    with open("src/steer_core/nnsight_steer.py", "r") as f:
        content = f.read()
    
    # We will wrap the tracing code in try...except
    target = """            with lma.generate(tok_batch, max_new_tokens=max_phase1, temperature=temperature,
                              pad_token_id=tokenizer.pad_token_id, top_p=top_p) as _gen:
                for j in range(max_phase1):"""
    
    replacement = """            with lma.generate(tok_batch, max_new_tokens=max_phase1, temperature=temperature,
                              pad_token_id=tokenizer.pad_token_id, top_p=top_p) as _gen:
                try:
                    for j in range(max_phase1):"""
    
    content = content.replace(target, replacement)
    
    target2 = """                phase1_output = lma.generator.output.save()"""
    replacement2 = """                    phase1_output = lma.generator.output.save()
                except Exception as e:
                    import traceback
                    print("TRACING ERROR CAUGHT:", repr(e))
                    traceback.print_exc()
                    raise e"""
    
    content = content.replace(target2, replacement2)
    
    with open("src/steer_core/nnsight_steer.py", "w") as f:
        f.write(content)

patch_file()
