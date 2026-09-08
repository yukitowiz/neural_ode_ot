import pickle
with open('exp_033_conditional_node_20260907_171542_1909643_position_leiden_integrated/global/checkpoints/condition_encoder.pkl', 'rb') as f:
    enc = pickle.load(f)
print(enc.categories_[0])
