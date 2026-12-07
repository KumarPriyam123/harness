"""Colab: report installed vLLM/torch, then time a short fp16 generation, streaming all output (no long silences)."""
import subprocess
import sys
import textwrap

test = textwrap.dedent('''
    import time, torch, vllm, transformers
    from vllm import LLM, SamplingParams
    print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__, flush=True)
    t = time.time()
    llm = LLM("Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17", dtype="float16",
              max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
    print(f"load {time.time() - t:.0f}s", flush=True)
    tok = llm.get_tokenizer()
    msgs = [[{"role": "user", "content": f"What is {a} * {a + 7}? Think step by step."}] for a in range(11, 43)]
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=True) for m in msgs]
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=1024, seed=1)
    t = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t
    n = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"RESULT {len(prompts)} prompts, {n} tokens in {dt:.1f}s = {n / dt:.0f} tok/s", flush=True)
    print(repr(outs[0].outputs[0].text[:300]), flush=True)
''')
if subprocess.run([sys.executable, "-c", "import vllm"], capture_output=True).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "vllm==0.34.0"], check=True)  # streams pip progress
p = subprocess.Popen([sys.executable, "-c", test], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if any(k in line for k in ("vllm ", "load ", "RESULT", "Error", "error", "Traceback", "'")) or "INFO" not in line:
        print(line.rstrip()[-300:], flush=True)
print("exit", p.wait())
