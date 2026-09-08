with open("runners/unified_pipeline_runner.py", "r") as f:
    content = f.read()

content = content.replace('print(f"\n{\'=\'*50}\n[INFO] Starting GLOBAL Model Training\n{\'=\'*50}")', 'print(f"\\n{\'=\'*50}\\n[INFO] Starting GLOBAL Model Training\\n{\'=\'*50}")')
content = content.replace('print(f"\n{\'=\'*50}\n[INFO] Starting Zero-Shot Inference for REGION: {region}\n{\'=\'*50}")', 'print(f"\\n{\'=\'*50}\\n[INFO] Starting Zero-Shot Inference for REGION: {region}\\n{\'=\'*50}")')

with open("runners/unified_pipeline_runner.py", "w") as f:
    f.write(content)
