import sys

def patch_file():
    with open("src/steer_core/nnsight_steer.py", "r") as f:
        content = f.read()
    
    target = """                try:
                    phase1_output = lma.generator.output.save()
                except Exception as e1:"""
    
    replacement = """                try:
                    phase1_output = lma.generator.output.save()
                except BaseException as e1:
                    import traceback
                    print(f"!!! BASE EXCEPTION CAUGHT: {type(e1)} {e1} !!!")
                    traceback.print_exc()"""
    
    content = content.replace(target, replacement)
    
    with open("src/steer_core/nnsight_steer.py", "w") as f:
        f.write(content)

patch_file()
