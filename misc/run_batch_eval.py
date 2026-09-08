import sys
sys.path.append("/home/yamamoto/workspace/brain/neural_ode_ot")

from pipeline.config import Config
from pipeline.core.data import load_data
import os

def evaluate(method):
    print(f"--- Evaluating {method} ---")
    cfg = Config()
    cfg.data.batch_correction_method = method
    cfg.data.use_integrated_data = True
    cfg.data.are_all_data_used_for_train = True
    
    # Force recreation of filtered data to run the evaluation block
    filtered_path = cfg.data.h5ad_path
    if os.path.exists(filtered_path):
        os.remove(filtered_path)
    
    try:
        load_data(cfg.data)
        print(f"Success for {method}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error for {method}: {e}")

if __name__ == "__main__":
    evaluate("combat")
    evaluate("mnn")
