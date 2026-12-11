"""Oracle for the harness: writes the known answers. It does NOT derive them from /app."""
import json, os
ANSWER = {
 "source_file": "fleetrain/runtime/shard/param_slicing.py",
 "function": "free_param",
 "explanation": "oracle: known answers",
 "local_gradient": [
  {
   "rank": 1,
   "step": 4,
   "tensor": "tok.weight",
   "value": "wrong"
  },
  {
   "rank": 0,
   "step": 3,
   "tensor": "blocks.0.attn.in_proj_weight",
   "value": "correct"
  },
  {
   "rank": 3,
   "step": 5,
   "tensor": "blocks.0.attn.out_proj.bias",
   "value": "correct"
  },
  {
   "rank": 3,
   "step": 7,
   "tensor": "blocks.0.ln1.bias",
   "value": "wrong"
  },
  {
   "rank": 1,
   "step": 0,
   "tensor": "blocks.3.ln2.weight",
   "value": "correct"
  },
  {
   "rank": 2,
   "step": 2,
   "tensor": "blocks.0.attn.in_proj_bias",
   "value": "correct"
  }
 ],
 "applied": [
  {
   "step": 1,
   "tensor": "blocks.0.ln2.bias",
   "value": "correct"
  },
  {
   "step": 0,
   "tensor": "blocks.2.fc2.weight",
   "value": "correct"
  },
  {
   "step": 6,
   "tensor": "tok.weight",
   "value": "wrong"
  },
  {
   "step": 4,
   "tensor": "blocks.4.ln1.weight",
   "value": "correct"
  }
 ]
}
json.dump(ANSWER, open(os.path.join(os.environ.get("APP_DIR", "/app"), "answer.json"), "w"), indent=1)
