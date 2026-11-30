with open('Datavidia_2026/task3/kernels/exp07_infer/script.py') as f:
    text = f.read()

target = '''    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", CFG)

    eval_models = []
    for g in range(max(1, n_gpus)):
        m = InterleavedMetaTransformer(
            vocab_size=VOCAB_SIZE,
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            max_len=cfg["max_len"],
            amp_dtype=amp_dtype,
        )
        m.load_state_dict(ckpt["model"])'''

replacement = '''    ckpt = torch.load(weights_path, map_location="cpu")
    # ckpt is state_dict directly or dict with 'model'
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    eval_models = []
    for g in range(max(1, n_gpus)):
        m = InterleavedMetaTransformer(
            vocab_size=VOCAB_SIZE,
            d_model=CFG["d_model"],
            n_heads=CFG["n_heads"],
            d_ff=CFG["d_ff"],
            n_layers=CFG["n_layers"],
            dropout=0.0,
            max_len=2560,
        )
        m.load_state_dict(state_dict)'''

if target in text:
    text = text.replace(target, replacement)
    with open('Datavidia_2026/task3/kernels/exp07_infer/script.py', 'w') as f:
        f.write(text)
    print("Patched model loading successfully!")
else:
    print("Target block not matched exactly, inspecting surrounding lines...")
