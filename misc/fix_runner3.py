with open("runners/unified_pipeline_runner.py", "r") as f:
    lines = f.readlines()

new_lines = []
i = 0
while i < len(lines):
    if 'print(f"' in lines[i] and not lines[i].strip().endswith('")'):
        # We found a multiline string
        if '[INFO] Starting GLOBAL Model Training' in lines[i+2]:
            new_lines.append('        print(f"\\n{\'=\'*50}\\n[INFO] Starting GLOBAL Model Training\\n{\'=\'*50}")\n')
            i += 5
            continue
        elif '[INFO] Starting Zero-Shot Inference for REGION: {region}' in lines[i+2]:
            new_lines.append('            print(f"\\n{\'=\'*50}\\n[INFO] Starting Zero-Shot Inference for REGION: {region}\\n{\'=\'*50}")\n')
            i += 5
            continue
    new_lines.append(lines[i])
    i += 1

with open("runners/unified_pipeline_runner.py", "w") as f:
    f.writelines(new_lines)
