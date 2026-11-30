with open('Datavidia_2026/task3/kernels/exp07_infer/script.py') as f:
    text = f.read()

target = '''def find_weights_path():
    candidates = [
        "/kaggle/input/datavidia26-task3-exp07-weights/exp07_best.pt",
        "/kaggle/input/exp07-best/exp07_best.pt",
        "exp07_best.pt"
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("exp07_best.pt not found in inputs!")'''

replacement = '''def find_weights_path():
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f == "exp07_best.pt":
                p = os.path.join(root, f)
                print(f"Discovered weights at: {p}", flush=True)
                return p
    for root, dirs, files in os.walk("."):
        for f in files:
            if f == "exp07_best.pt":
                p = os.path.join(root, f)
                print(f"Discovered weights at: {p}", flush=True)
                return p
    # Fallback debug print
    print("Files in /kaggle/input:", flush=True)
    for root, dirs, files in os.walk("/kaggle/input"):
        print(root, files, flush=True)
    raise FileNotFoundError("exp07_best.pt not found in inputs!")'''

if target in text:
    text = text.replace(target, replacement)
    with open('Datavidia_2026/task3/kernels/exp07_infer/script.py', 'w') as f:
        f.write(text)
    print("Updated find_weights_path successfully!")
else:
    print("Target not found!")
