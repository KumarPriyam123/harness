"""Probe pinned BF16 weight tensors and the published edit. Python 3.13+."""
import array
import hashlib
import json
import math
import struct
import sys
import urllib.request

BASE = "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors-00001-of-00001.safetensors"
EDITED = "https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming/resolve/d1671a178705bcab7644806d23c535517f35723b/model.safetensors-00001-of-00001.safetensors"
AUDIT = "https://raw.githubusercontent.com/ianbruton/weight-space-programming-followup/2577e1a801f07f16a4ba1fd65042df72abe661fc/docs/data/part1/bytes.json"


def read_range(start, end, url):
    request = urllib.request.Request(f"{url}?range={start}-{end}",
                                     headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
            raise ValueError("Wrong byte range from weights server")
        data = response.read()
    assert len(data) == end - start + 1
    return data


def normalize(values):
    norm = math.sqrt(math.sumprod(values, values))
    return [x / norm for x in values]


def main():
    headers = {}
    for url in (BASE, EDITED):
        size, = struct.unpack("<Q", read_range(0, 7, url))
        headers[url] = (size, json.loads(read_range(8, 7 + size, url)))
    audit = json.load(urllib.request.urlopen(AUDIT, timeout=30))
    edit = {t["tensor"]: t for t in audit["tensors"]}
    prefix = "model.language_model.layers."
    cols15 = edit[prefix + "15.mlp.down_proj.weight"]["edited_columns"]
    cols19 = edit[prefix + "19.mlp.down_proj.weight"]["edited_columns"]
    assert len(set(cols15)) == len(set(cols19)) == 64
    hashes = {}

    def read_weights(name, shape, url=BASE):
        header_size, header = headers[url]
        meta = header[name]
        assert meta["dtype"] == "BF16" and meta["shape"] == shape
        start, end = meta["data_offsets"]
        raw = read_range(8 + header_size + start, 7 + header_size + end, url)
        label = "base" if url == BASE else "edited"
        digest = hashlib.sha256(raw).hexdigest()
        hashes[label + ":" + name] = digest
        if name in edit:
            assert digest == edit[name][label + "_sha256"]
        words = array.array("H", raw)
        if sys.byteorder != "little":
            words.byteswap()
        # The upper 16 bits of an IEEE float32 hold the complete BF16 value.
        floats = array.array("f")
        floats.frombytes(array.array("I", (word << 16 for word in words)).tobytes())
        return floats

    down = read_weights(prefix + "15.mlp.down_proj.weight", [1024, 3584])
    new_down = read_weights(prefix + "15.mlp.down_proj.weight", [1024, 3584], EDITED)
    senders = {j: normalize(down[j::3584]) for j in cols15}
    panels = {}
    comparisons = {}
    for projection in ["gate_proj", "up_proj"]:
        weights = read_weights(prefix + "19.mlp." + projection + ".weight", [3584, 1024])
        receivers = {k: normalize(weights[1024*k:1024*(k+1)]) for k in cols19}
        candidates = [(math.sumprod(v, u), j, k) for j,v in senders.items() for k,u in receivers.items()]
        candidates.sort(key=lambda x: abs(x[0]), reverse=True)
        leaders = []
        for c, j, k in candidates[:5]:
            v, u = senders[j], receivers[k]
            ranked = sorted(range(len(v)), key=lambda i: abs(v[i]*u[i]), reverse=True)
            entry = {"sender_L15": j, "receiver_L19": k, "signed_cosine": round(c, 6),
                     "top_contributing_residual_coordinate": ranked[0]}
            for n in (1, 5):
                keep = ranked[n:]
                vr = normalize([v[i] for i in keep])
                ur = normalize([u[i] for i in keep])
                entry[f"cosine_excluding_top_{n}_coordinates"] = round(math.sumprod(vr, ur), 6)
            leaders.append(entry)
        panels[projection] = leaders
        # Follow up the strongest *original gate* pair, fixed across both projections.
        src, dst = 2, 95
        orig = down[src::3584]
        modified = new_down[src::3584]
        delta = [after-before for before,after in zip(orig,modified)]
        vectors = {"original":orig, "edited":modified, "change_only":delta}
        comp = {}
        for label, vector in vectors.items():
            unit = normalize(vector)
            value = math.sumprod(unit,receivers[dst])
            others = (normalize(weights[k*1024:(k+1)*1024]) for k in range(3584) if k != dst)
            rank = 1 + sum(abs(math.sumprod(unit,row)) > abs(value) for row in others)
            comp[label] = {"cosine":round(value,6), "absolute_rank_among_3584_receivers":rank,
                           "dot_with_raw_receiver":round(math.sumprod(vector,weights[dst*1024:(dst+1)*1024]),6)}
        comparisons[projection] = comp
    print(json.dumps({"base":BASE, "edited":EDITED,"edit_metadata":AUDIT, "tensor_sha256":hashes,
                      "pair_2_to_95":comparisons,
                      "pairs_per_projection":len(senders)*len(cols19), "top_by_absolute_cosine":panels},
                     indent=2))


if __name__ == "__main__":
    main()
