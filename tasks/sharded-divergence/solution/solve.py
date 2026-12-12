"""Oracle for the harness: writes the known answers. It does NOT derive them from /app."""
import json, os
ANSWER = {
 "source_file": "fleetrain/runtime/shard/param_slicing.py",
 "function": "free_param",
 "explanation": "oracle: known answers",
 "local_gradient": [
  {
   "rank": 2,
   "step": 1,
   "tensor": "pos",
   "value": "wrong"
  },
  {
   "rank": 1,
   "step": 0,
   "tensor": "blocks.0.fc2.bias",
   "value": "correct"
  },
  {
   "rank": 3,
   "step": 0,
   "tensor": "blocks.0.attn.in_proj_bias",
   "value": "wrong"
  },
  {
   "rank": 3,
   "step": 0,
   "tensor": "blocks.4.attn.in_proj_weight",
   "value": "correct"
  },
  {
   "rank": 0,
   "step": 1,
   "tensor": "blocks.0.ln1.weight",
   "value": "wrong"
  },
  {
   "rank": 1,
   "step": 1,
   "tensor": "blocks.0.ln1.bias",
   "value": "wrong"
  },
  {
   "rank": 2,
   "step": 6,
   "tensor": "blocks.0.ln2.bias",
   "value": "correct"
  }
 ],
 "applied": [
  {
   "step": 0,
   "tensor": "blocks.4.attn.out_proj.bias",
   "value": "correct"
  },
  {
   "step": 1,
   "tensor": "blocks.0.attn.in_proj_bias",
   "value": "correct"
  },
  {
   "step": 1,
   "tensor": "blocks.1.ln2.bias",
   "value": "correct"
  },
  {
   "step": 2,
   "tensor": "blocks.0.fc1.weight",
   "value": "correct"
  },
  {
   "step": 0,
   "tensor": "blocks.0.fc1.bias",
   "value": "correct"
  }
 ]
}
json.dump(ANSWER, open(os.path.join(os.environ.get("APP_DIR", "/app"), "answer.json"), "w"), indent=1)
