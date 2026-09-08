import re

def parse_diff(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()
        
    added_funcs = []
    removed_funcs = []
    
    for line in lines:
        if line.startswith("+    def ") or line.startswith("+def "):
            match = re.search(r'\+ *def ([a-zA-Z0-9_]+)\(', line)
            if match:
                added_funcs.append(match.group(1))
        elif line.startswith("-    def ") or line.startswith("-def "):
            match = re.search(r'\- *def ([a-zA-Z0-9_]+)\(', line)
            if match:
                removed_funcs.append(match.group(1))
                
    print("=== Functions Added ===")
    for f in added_funcs:
        print(f"  + {f}")
        
    print("=== Functions Removed ===")
    for f in removed_funcs:
        print(f"  - {f}")

if __name__ == "__main__":
    parse_diff("diff_workflow.txt")
