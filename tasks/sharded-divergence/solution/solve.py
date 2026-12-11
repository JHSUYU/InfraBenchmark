"""Oracle for the harness: writes the known answers. It does NOT derive them from /app."""
import json, os
ANSWER = {
 "source_file": "fleetrain/runtime/shard/param_slicing.py",
 "function": "free_param",
 "explanation": "oracle: known answers",
 "local_gradient": [
  {
   "rank": 0,
   "step": 0,
   "tensor": "blocks.2.fc1.weight",
   "value": "correct"
  },
  {
   "rank": 2,
   "step": 7,
   "tensor": "blocks.0.fc2.bias",
   "value": "correct"
  },
  {
   "rank": 2,
   "step": 0,
   "tensor": "blocks.4.fc1.bias",
   "value": "correct"
  },
  {
   "rank": 1,
   "step": 5,
   "tensor": "blocks.0.ln2.bias",
   "value": "wrong"
  },
  {
   "rank": 3,
   "step": 2,
   "tensor": "blocks.0.attn.in_proj_weight",
   "value": "wrong"
  },
  {
   "rank": 0,
   "step": 4,
   "tensor": "blocks.4.ln2.bias",
   "value": "correct"
  }
 ],
 "applied": [
  {
   "step": 2,
   "tensor": "blocks.0.fc1.weight",
   "value": "wrong"
  },
  {
   "step": 6,
   "tensor": "blocks.5.attn.out_proj.weight",
   "value": "correct"
  },
  {
   "step": 0,
   "tensor": "blocks.5.ln2.bias",
   "value": "correct"
  },
  {
   "step": 4,
   "tensor": "blocks.0.fc2.bias",
   "value": "correct"
  }
 ]
}
json.dump(ANSWER, open(os.path.join(os.environ.get("APP_DIR", "/app"), "answer.json"), "w"), indent=1)
