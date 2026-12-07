"""Colab smoke test: install the pinned vLLM and generate with Qwen3.5-0.8B in fp16 on the runtime's GPU.

Run on a Colab session: & .\\tools\\colab\\colab.ps1 exec -s <name> -f tools/colab/smoke_vllm.py
Prints install time, versions, and decode speed for a small batch with thinking on.
"""
import subprocess
import sys
import textwrap
import time

t0 = time.time()
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.34.0"], capture_output=True, text=True)
print("pip exit", r.returncode, f"{time.time() - t0:.0f}s", r.stderr[-1500:], flush=True)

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
    print(f"{len(prompts)} prompts, {n} tokens in {dt:.1f}s = {n / dt:.0f} tok/s", flush=True)
    print(repr(outs[0].outputs[0].text[:300]))
''')
r = subprocess.run([sys.executable, "-c", test], capture_output=True, text=True)
print("test exit", r.returncode)
print(r.stdout[-3000:])
if r.returncode:
    print(r.stderr[-4000:])
