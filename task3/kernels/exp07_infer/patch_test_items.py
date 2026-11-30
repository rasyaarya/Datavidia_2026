with open('Datavidia_2026/task3/kernels/exp07_infer/script.py') as f:
    text = f.read()

target = '''    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    test_items = parse_test_queries(test_df)
    print(f"Loaded {len(test_items)} test queries across {test_df['task_id'].nunique()} tasks.")'''

replacement = '''    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    test_sup = defaultdict(list)
    for _, r in test_df[test_df["role"] == "support"].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    tr_ids = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    for _, r in train_df[train_df["task_id"].isin(tr_ids)].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    tq_map = {
        r["row_id"]: (r["row_id"], r["input"], test_sup[r["task_id"]], "")
        for _, r in test_df[test_df["role"] == "query"].iterrows()
    }
    test_items = [tq_map[rid] for rid in sub_sample["row_id"]]
    print(f"Loaded {len(test_items)} test queries across {test_df['task_id'].nunique()} tasks.", flush=True)'''

if target in text:
    text = text.replace(target, replacement)
    with open('Datavidia_2026/task3/kernels/exp07_infer/script.py', 'w') as f:
        f.write(text)
    print("Patched script.py successfully!")
else:
    print("Error: target not found in script.py")
