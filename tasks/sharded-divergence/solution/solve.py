"""Oracle for the harness: writes the known answers. It does NOT derive them from /app."""
import json, os
ANSWER = {
 "source_file": "fleetrain/runtime/shard/param_slicing.py",
 "function": "free_param",
 "explanation": "oracle: known answers",
 "local_gradient": [
  {
   "rank": 2,
   "step": 0,
   "tensor": "blocks.3.attn.out_proj.weight",
   "value": "correct"
  },
  {
   "rank": 1,
   "step": 7,
   "tensor": "blocks.0.ln1.weight",
   "value": "correct"
  },
  {
   "rank": 2,
   "step": 5,
   "tensor": "tok.weight",
   "value": "correct"
  },
  {
   "rank": 3,
   "step": 6,
   "tensor": "blocks.0.attn.in_proj_bias",
   "value": "correct"
  },
  {
   "rank": 0,
   "step": 0,
   "tensor": "blocks.1.attn.in_proj_bias",
   "value": "wrong"
  },
  {
   "rank": 0,
   "step": 4,
   "tensor": "blocks.0.ln2.bias",
   "value": "correct"
  },
  {
   "rank": 3,
   "step": 0,
   "tensor": "blocks.5.fc1.weight",
   "value": "correct"
  }
 ],
 "applied": [
  {
   "step": 5,
   "tensor": "blocks.0.attn.in_proj_weight",
   "value": "correct"
  },
  {
   "step": 0,
   "tensor": "blocks.3.attn.out_proj.bias",
   "value": "correct"
  },
  {
   "step": 7,
   "tensor": "blocks.0.ln1.weight",
   "value": "correct"
  },
  {
   "step": 3,
   "tensor": "blocks.0.ln2.bias",
   "value": "correct"
  },
  {
   "step": 0,
   "tensor": "blocks.1.attn.in_proj_bias",
   "value": "wrong"
  }
 ]
}
json.dump(ANSWER, open(os.path.join(os.environ.get("APP_DIR", "/app"), "answer.json"), "w"), indent=1)
