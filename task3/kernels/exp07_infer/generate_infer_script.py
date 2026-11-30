import re

with open('Datavidia_2026/task3/kernels/exp07_word_interleaved/train_exp07.py') as f:
    text = f.read()

header = text[:text.find('def main():')]

infer_code = '''
def find_weights_path():
    candidates = [
        "/kaggle/input/datavidia26-task3-exp07-weights/exp07_best.pt",
        "/kaggle/input/exp07-best/exp07_best.pt",
        "exp07_best.pt"
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("exp07_best.pt not found in inputs!")

def main():
    t0 = time.time()
    data_dir = find_data_dir()
    weights_path = find_weights_path()
    n_gpus = torch.cuda.device_count()
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    print(f"EXP-07 Standalone Infer | weights={weights_path} | data={data_dir} | n_gpus={n_gpus} | AMP={amp_dtype}")

    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    test_items = parse_test_queries(test_df)
    print(f"Loaded {len(test_items)} test queries across {test_df['task_id'].nunique()} tasks.")

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", CFG)

    eval_models = []
    for g in range(max(1, n_gpus)):
        m = InterleavedMetaTransformer(
            vocab_size=len(VOCAB),
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            max_len=cfg["max_len"],
            amp_dtype=amp_dtype,
        )
        m.load_state_dict(ckpt["model"])
        target_device = f"cuda:{g}" if torch.cuda.is_available() else "cpu"
        m.to(target_device).eval()
        eval_models.append(m)

    print(f"Running Inference on Test Items (n={len(test_items)}, beam=8, batch_size=16, n_tta=6)...", flush=True)
    test_raw = parallel_tta_eval(eval_models, test_items, n_tta=6, beam_size=8, batch_size=16)
    test_df_out, _, _, fbt = aggregate_tta(test_raw, test_items)

    test_df_out.to_csv("exp07_test_beams.csv", index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp07_test_sub.csv", index=False)

    md5 = hashlib.md5(open("exp07_test_sub.csv", "rb").read()).hexdigest()
    print(f"Done! Saved exp07_test_beams.csv and exp07_test_sub.csv")
    print(f"Stats: rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | fallback={100*fbt:.2f}% | MD5={md5}")
    print(f"Total time elapsed: {(time.time()-t0)/60.0:.2f}m")

if __name__ == "__main__":
    main()
'''

with open('Datavidia_2026/task3/kernels/exp07_infer/script.py', 'w') as f:
    f.write(header + infer_code)

print("Generated script.py successfully!")
