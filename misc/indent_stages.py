import re

def process_file(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()
        
    out_lines = []
    i = 0
    
    # We want to wrap from "7. Gene Ranking" to the end of the method (or rather, we wrap each major section)
    # The sections are:
    # 7. Gene Ranking & Ranking Summary (from legacy modules) -> clustering
    # 8. Kinematic Analysis & Clustering -> clustering
    # 9.5 Non-linear Co-expression Discovery -> clustering
    # 9.6 Dimension Reduction Validation (PCA & Cophenetic Correlation) -> clustering
    # 10. GRN Inference? (Let's check if it exists)
    # 12. Causal analysis -> causal
    # 12.5 BINN Downstream Prediction (Phase 3) -> visualization
    # 13. summary.txt -> visualization
    # SINDy Cluster Analysis -> sindy
    # SINDy Global Grid Search -> sindy
    
    stage_markers = [
        ("7. Gene Ranking", "clustering"),
        ("8. Kinematic Analysis", "clustering"),
        ("9.5 Non-linear", "clustering"),
        ("9.6 Dimension", "clustering"),
        ("12. Causal", "causal"),
        ("12.5 BINN", "visualization"),
        ("13. summary.txt", "visualization"),
        ("SINDy Cluster Analysis", "sindy"),
        ("SINDy Global Grid Search", "sindy"),
        ("GRN & Functional Enrichment", "grn")
    ]
    
    current_stage = None
    
    while i < len(lines):
        line = lines[i]
        
        # Check if line matches any stage marker
        found_marker = False
        for marker, stage in stage_markers:
            if marker in line:
                current_stage = stage
                found_marker = True
                break
                
        if found_marker:
            out_lines.append(line)
            # Find the actual code start (skip comments/empty lines)
            j = i + 1
            while j < len(lines) and (lines[j].strip() == "" or lines[j].strip().startswith("#")):
                out_lines.append(lines[j])
                j += 1
            
            # Insert the if statement
            out_lines.append(f"        if self.cfg.stages.{current_stage}:\n")
            
            # Now indent everything until the next marker or end of function
            while j < len(lines):
                next_line = lines[j]
                # If we hit a new marker or end of function (which is indented < 8 spaces)
                if any(m in next_line for m, _ in stage_markers) or (next_line.strip() != "" and not next_line.startswith("        ")):
                    break
                
                if next_line.strip() == "":
                    out_lines.append(next_line)
                else:
                    out_lines.append("    " + next_line)
                j += 1
            
            i = j
            continue
            
        out_lines.append(line)
        i += 1
        
    with open(filepath, "w") as f:
        f.writelines(out_lines)

process_file("pipeline/workflow.py")
print("Done")
