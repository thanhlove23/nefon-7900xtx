"""Validate the launcher profile and emit argv entries, never shell source."""
import json
import math
import sys
from pathlib import Path

def fail(message):
    sys.exit("nefon-0428: " + message)

def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        fail("duplicate config key")
    return result

def check_keys(obj, keys, label):
    if type(obj) is not dict:
        fail(f"{label} must be an object")
    diff = set(obj) ^ set(keys.split())
    if diff:
        fail(f"{label}: unknown or missing keys {sorted(diff)}")

def group(name, flags="", **fields):
    obj = cfg[name]
    fields.update(dict.fromkeys(flags.split(), (0, 1)))
    check_keys(obj, " ".join(fields), name)
    for key, spec in fields.items():
        val = obj[key]
        if spec is str:
            ok = type(val) is str and val.strip() and val.isprintable()
        elif spec is float:
            ok = type(val) in (float, int) and 0 <= val <= 3.4e38 and math.isfinite(val)
        elif isinstance(spec, range):
            ok = type(val) is int and val in spec
        else:
            ok = type(val) is type(spec[0]) and val in spec
        if not ok:
            fail(f"{name}.{key}: expected {spec}, got {val!r}")
    return obj

def note(msg):
    print("nefon-0428: " + msg, file=sys.stderr)

(path, preset, port_arg, gaad_arg, mask_arg, trim_arg, mtp_arg, probe, *mode) = sys.argv[1:]
is_mia = mode == ["mia"]
try:
    with open(path,encoding="utf-8") as f:
        cfg = json.load(f, object_pairs_hook=unique)
except (ValueError, OSError) as exc:
    fail(str(exc))
# Keep existing MACaQ configs usable. Mia never falls back to MUL1 weights.
formats = ("int8","kvarn-k4v2","kvarn-k4v4")
mia = None
if isinstance(cfg, dict) and "mia" in cfg:
    # Older launchers stored independent KV overrides here. Never let them
    # shadow the shared cache settings, even when loading an older file.
    if isinstance(cfg["mia"], dict):
        old_keys = {"main_type", "mtp_type", "capacity_tokens"} & cfg["mia"].keys()
        if old_keys:
            note("obsolete mia cache keys ignored. Use kv_cache for both models.")
            for key in old_keys:
                del cfg["mia"][key]
    mia = group("mia", path=str, id=str)
    if not Path(mia["path"]).is_absolute():
        fail("mia.path must be an absolute model directory")
    del cfg["mia"]
check_keys(cfg, "preset model server kv_cache prefix_cache vram mtp gaad ngram prefill moe qsa hc gdn", "config")
if cfg["preset"] not in ("performance", "safe"):
    fail("preset must be performance or safe")
preset = preset or cfg["preset"]
if preset not in ("performance","safe","auto","experimental","k4v4"):
    fail("invalid preset")
model = group("model", path=str, id=str)
if not Path(model["path"]).is_absolute():
    fail("model.path must be an absolute model directory")
server = group("server","think_budget_from_effort",host=("127.0.0.1",),port=range(1,65536),
               device=(0,),max_batch=range(1,9),default_max_tokens=range(1,2**31),
               cap_max_tokens=range(1,2**31),think_budget=range(-1,2**31))
if server["default_max_tokens"] > server["cap_max_tokens"]:
    fail("default_max_tokens exceeds cap_max_tokens")
kv = group("kv_cache","upstream_wmma",main_type=formats,mtp_type=(*formats,"auto"),
           capacity_tokens=range(256,2**31-256),max_context=range(256,2**31-256))
prefix = group("prefix_cache","enabled async_dma vram_skip tail_cache",ram_gib=range(1,2**31),kv_percent=range(50,93))
vram = group("vram","trim_lazy share_mtp_rotor relocate_replay canaries",arena_mib=range(0,2**31))
m = group("mtp","enabled shortlist ko_full_vocab prompt_seed_only accepted_refresh exact_draft_top1 fused_norm_wht",
          draft_k=range(1,16),ko_max_blocks=range(0,1941),margin=float)
g = group("gaad","enabled",max_k=range(1,6))
ng = group("ngram","draft mmap")
pf = group("prefill",chunk_tokens=range(64,4097),exl3_hip_db=(0,64,128),exl3_cublas=range(4))
moe = group("moe","prefill_shared_aux dual_stream router_wht routed_first fused_gather",tile_m=(32,64))
qsa = group("qsa","fused_idx_pf fused_indexer idx_reg_f16 kvarn_uint4 q_f16_direct union8_group sp8q",vskip_eps=float)
hc = group("hc","fp16 fused_epilogue rms4_singlepass")
gdn = group("gdn","bypass_scatter fused_conv_norm")

if is_mia:
    if mia is None:
        fail("missing mia section in config.json")
    model = mia

port = port_arg or str(server["port"])
if not port.isascii() or not port.isdigit() or port.startswith("0") or len(port)>5 or int(port)>65535:
    fail("expected port 1..65535")
body = kv["main_type"]
mtp = mtp_arg or {"experimental":"auto","auto":"auto","k4v4":"kvarn-k4v4"}.get(preset,kv["mtp_type"])
if preset == "k4v4":  # Legacy MTP-format shortcut inherits the configured performance switches.
    preset = cfg["preset"]
tokens = min(kv["max_context"],kv["capacity_tokens"])
if kv["max_context"] != kv["capacity_tokens"]:
    note(f"RAM-only context limited to {tokens} by the smaller KV/context setting")
if m["enabled"] and server["max_batch"]!=1:
    fail("linked MTP requires server.max_batch=1")
if m["enabled"] and mtp!="int8" and vram["arena_mib"]:
    fail("packed MTP requires vram.arena_mib=0")
if not m["enabled"]:
    mtp="off"
if prefix["tail_cache"] and (m["enabled"] or body=="int8" or not prefix["enabled"]):
    fail("tail_cache requires enabled prefix cache, packed body and MTP off")

standard = "1111" if preset in ("performance","experimental") else "0000"
mask = mask_arg or (''.join(map(str,(m["prompt_seed_only"],m["accepted_refresh"],m["exact_draft_top1"],moe["prefill_shared_aux"]))) if preset=="performance" else standard)
if not m["enabled"]:
    mask="000"+mask[3]
trim = trim_arg or ''.join(str(vram[k]) for k in ("trim_lazy","share_mtp_rotor","relocate_replay"))
canary = int(probe) or vram["canaries"]
compatible = (m["enabled"] and not vram["arena_mib"] and tokens<=262144
              and pf["chunk_tokens"]==2048 and prefix["enabled"] and prefix["ram_gib"]==8)
# Only two KVarN caches have a rotation workspace to share. INT8 still
# supports exact-prefix metadata omission and disjoint replay storage.
can_share = body!="int8" and mtp!="int8"
full_trim = "111" if can_share else "101"
effective = trim if compatible else "000"
if not can_share:
    effective=effective[0]+"0"+effective[2]
if body!="int8" and not qsa["q_f16_direct"]:
    effective=effective[:2]+"0"
if trim!=effective:
    if trim_arg:
        fail("explicit trim incompatible with KV, prefix, prefill or QSA settings")
    if not compatible:
        reason="requires native MTP, automatic arena, up to 262144 tokens, PP2048 and RAM ring 8 GiB"
    else:
        reasons=[]
        if trim[1]!=effective[1]: reasons.append("INT8 has no KVarN rotor to share")
        if trim[2]!=effective[2]: reasons.append("KVarN replay requires direct F16 Q")
        reason=", ".join(reasons)
    note(f"trim {trim} -> {effective}: {reason}")
    trim=effective
if canary and trim=="000":
    fail("canaries require active trim")
gaad = gaad_arg if gaad_arg!="auto" else ("on" if g["enabled"] else "off")
if preset!="performance" or mask!="1111" or trim!=full_trim or canary:
    if gaad_arg=="on":
        fail("GaaD requires standard performance settings")
    if gaad=="on" and preset=="performance":
        note("GaaD disabled outside standard performance profile")
    gaad="off"

args=["--model",model["path"],"--model-id",model["id"],"--host",server["host"],"--port",port,
      "--kv-cache",body,"--max-context",tokens,"--vram-kv-cap",tokens,"--max-batch",server["max_batch"]]
if m["enabled"]:
    args.extend(["--mtp","--mtp-kv-cache",mtp,"--mtp-kv-cap",tokens,"--draft-k",m["draft_k"]])
args.extend(["--prefill-chunk",pf["chunk_tokens"]])
if prefix["enabled"]:
    args.extend(["--prefix-ring-gib",prefix["ram_gib"]])
    if prefix["kv_percent"]!=67:
        args.extend(["--prefix-kv-pct",prefix["kv_percent"]])
else:
    args.append("--no-prefix-ring")
if not ng["draft"]: args.append("--no-ngram-draft")
if ng["mmap"]: args.append("--mmap-ngram")
if server["think_budget_from_effort"]: args.append("--think-budget-from-effort")
for key,default in (("device",0),("default_max_tokens",4096),("cap_max_tokens",32768),("think_budget",-1)):
    if server[key]!=default:
        args.extend(["--"+key.replace("_","-"),server[key]])
if pf["exl3_cublas"]: args.extend(["--exl3-cublas",pf["exl3_cublas"]])
if vram["arena_mib"]: args.extend(["--vram-arena-mib",vram["arena_mib"]])

env = {
    "HF_HC_FP16":hc["fp16"], "HF_HIP_DUAL_STREAM_MOE":moe["dual_stream"],
    "NEFON_MTP_KO_MAX_BLKS":m["ko_max_blocks"], "NEFON_MTP_SHORTLIST":"auto" if m["shortlist"] else "0",
    "NEFON_HIP_HC_FUSED_EPILOGUE":hc["fused_epilogue"], "NEFON_HIP_MOE_ROUTER_WHT":moe["router_wht"],
    "NEFON_HIP_MOE_ROUTED_FIRST":moe["routed_first"], "NEFON_HIP_HC_RMS4_SINGLEPASS":hc["rms4_singlepass"],
    "NEFON_HIP_GDN_BYPASS_SCATTER":gdn["bypass_scatter"], "NEFON_HIP_GDN_FUSED_CONV_NORM":gdn["fused_conv_norm"],
    "NEFON_HIP_MTP_FUSED_NORM_WHT":m["fused_norm_wht"],
    **{"NEFON_QSA_"+k.upper():qsa[k] for k in ("fused_idx_pf","fused_indexer","idx_reg_f16","kvarn_uint4","q_f16_direct")},
    "NEFON_MTP_QSA_SEED_ONLY":mask[0], "NEFON_MAC_MTP_ACCEPTED_SEED_ONLY":mask[1],
    "NEFON_MAC_DRAFT_TOP1_EXACT":mask[2], "NEFON_MAC_PREFILL_SHARED_AUX":mask[3],
    "NEFON_W5_TRIM_LAZY":trim[0], "NEFON_W5_SHARE_MTP_ROTOR":trim[1],
    "NEFON_W5_RELOCATE_REPLAY":trim[2], "NEFON_W5_VRAM_CANARIES":canary
}
# Preserve the validated environment exactly for engine defaults.
optional = {
    "NEFON_PREFIX_ASYNC_DMA":(prefix["async_dma"],1), "NEFON_PREFIX_VRAM_SKIP":(prefix["vram_skip"],0),
    "NEFON_PREFIX_TAIL_CACHE":(prefix["tail_cache"],0), "NEFON_KV_UPSTREAM_WMMA":(kv["upstream_wmma"],0),
    "NEFON_MTP_KO_248K":(m["ko_full_vocab"],0), "NEFON_MTP_MARGIN":(m["margin"],0),
    "HF_EXL3_HIP_DB":(pf["exl3_hip_db"],128), "HF_MOE_TILE_M":(moe["tile_m"],64),
    "HF_MOE_FUSED_GATHER":(moe["fused_gather"],1), "NEFON_QSA_UNION8_GROUP":(qsa["union8_group"],0),
    "HF_QSA_SP8Q":(qsa["sp8q"],1), "HF_QSA_VSKIP_EPS":(qsa["vskip_eps"],0)
}
env.update({key:v for key,(v,default) in optional.items() if v!=default})
if gaad=="on":
    env.update(NEFON_GAAD_LITE=1,NEFON_GAAD_MAX_K=g["max_k"],NEFON_GAAD_TRACE=0)
print(preset,port,gaad,mask,trim,mtp,canary,tokens,len(env),sep="\n")
for key,val in env.items():
    print(f"{key}={val}")
print(*args,sep="\n")
