"""Oracle for the harness: writes the known answers. It does NOT derive them from /app."""
import json, os
ANSWER = {
 "source_file": "fleetrain/runtime/shard/param_slicing.py",
 "function": "free_param",
 "explanation": "oracle: known answers",
 "local_gradient": [
  {
   "rank": 3,
   "step": 0,
   "tensor": "blocks.1.ln1.bias",
   "value": "wrong"
  },
  {
   "rank": 3,
   "step": 7,
   "tensor": "blocks.0.fc1.weight",
   "value": "correct"
  },
  {
   "rank": 1,
   "step": 0,
   "tensor": "blocks.5.sink",
   "value": "correct"
  },
  {
   "rank": 1,
   "step": 1,
   "tensor": "blocks.0.ln1.bias",
   "value": "wrong"
  },
  {
   "rank": 1,
   "step": 6,
   "tensor": "blocks.0.sink",
   "value": "correct"
  },
  {
   "rank": 0,
   "step": 5,
   "tensor": "blocks.0.sink",
   "value": "correct"
  },
  {
   "rank": 2,
   "step": 3,
   "tensor": "blocks.0.attn.in_proj_bias",
   "value": "correct"
  }
 ],
 "applied": [
  {
   "step": 0,
   "tensor": "blocks.5.attn.in_proj_weight",
   "value": "correct"
  },
  {
   "step": 4,
   "tensor": "blocks.0.sink",
   "value": "correct"
  },
  {
   "step": 0,
   "tensor": "blocks.3.ln1.bias",
   "value": "wrong"
  },
  {
   "step": 3,
   "tensor": "blocks.0.ln1.weight",
   "value": "wrong"
  },
  {
   "step": 0,
   "tensor": "blocks.5.sink",
   "value": "correct"
  }
 ]
}
json.dump(ANSWER, open(os.path.join(os.environ.get("APP_DIR", "/app"), "answer.json"), "w"), indent=1)
